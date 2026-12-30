//! The normals that a model came with, kept as one number per triangle corner.
//!
//! Without them the creases of a mesh follow from the angles between its faces. A modeller can shade a
//! model otherwise: smooth over a sharp edge, creased on a flat one, bent towards a neighbour. A number
//! holds the normal relative to its own triangle, so it turns and bends along when the mesh is moved,
//! posed or sculpted, and is the same whichever corner of the triangle comes first in the list.
//!
//! The lower 26 bits hold the direction, which is never 0. The upper 6 bits hold which corners around a
//! vertex share a normal and stay together when the mesh bends; 0 stands for a corner on its own. The
//! number 0 stands for a corner without a normal of its own.

use crate::attr::{AttrColumn, AttrDomain, AttributeStore, semantic};
use crate::det_hash::{DetHashMap, det_map_with_capacity};
use crate::geometry::GeometryStore;
use crate::pool::parallel_for;
use crate::scene::Mesh;
use crate::topology::NONE;

type V3 = [f32; 3];

const HALF_BITS: u32 = 13;
const HALF: u32 = (1 << HALF_BITS) - 1;
const DIRECTION: u32 = (1 << (2 * HALF_BITS)) - 1;
const GROUPS: usize = 64;
/// Normals closer than half a degree are the same.
const SAME: f32 = 0.99996;
/// A mesh whose normals are all within about a degree of what its angles give needs none of its own.
const AS_SHADED: f32 = 0.9998;

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn unit(v: V3) -> Option<V3> {
    let l2 = dot(v, v);
    if l2 > 1e-24 && l2 < 1e24 {
        let inv = 1.0 / l2.sqrt();
        return Some([v[0] * inv, v[1] * inv, v[2] * inv]);
    }
    // Tiny triangles have cross products far below what f32 squares hold.
    let largest = v[0].abs().max(v[1].abs()).max(v[2].abs());
    if !(largest > 0.0 && largest.is_finite()) {
        return None;
    }
    let inv_max = 1.0 / largest;
    let s = [v[0] * inv_max, v[1] * inv_max, v[2] * inv_max];
    let inv_len = 1.0 / dot(s, s).sqrt();
    Some([s[0] * inv_len, s[1] * inv_len, s[2] * inv_len])
}

/// The axes that a corner's normal is stored in: the edge to the next corner, across it, and the normal of
/// the triangle, with twice its area. `p` starts with the corner itself.
fn axes(p: [V3; 3]) -> Option<([V3; 3], f32)> {
    let edge = unit(sub(p[1], p[0]))?;
    let face = cross(sub(p[1], p[0]), sub(p[2], p[0]));
    let up = unit(face)?;
    Some(([edge, cross(up, edge), up], dot(face, face).sqrt()))
}

#[inline]
fn pack(local: V3) -> u32 {
    let inv_sum = 1.0 / (local[0].abs() + local[1].abs() + local[2].abs());
    let (mut x, mut y) = (local[0] * inv_sum, local[1] * inv_sum);
    if local[2] < 0.0 {
        (x, y) = ((1.0 - y.abs()).copysign(x), (1.0 - x.abs()).copysign(y));
    }
    let half = |c: f32| (((c.clamp(-1.0, 1.0) + 1.0) * (0.5 * (HALF - 1) as f32)).round() as u32) + 1;
    half(x) | half(y) << HALF_BITS
}

#[inline]
fn unpack(code: u32) -> V3 {
    let half = |c: u32| ((c & HALF) as f32 - 1.0) / (HALF - 1) as f32 * 2.0 - 1.0;
    let (mut x, mut y) = (half(code), half(code >> HALF_BITS));
    let z = 1.0 - x.abs() - y.abs();
    if z < 0.0 {
        (x, y) = ((1.0 - y.abs()).copysign(x), (1.0 - x.abs()).copysign(y));
    }
    [x, y, z]
}

/// The normal that `code` gives the corner at `p[0]`, as long as twice the area of the triangle. None if the corner has
/// no normal of its own or the triangle no area.
pub(crate) fn weighted_normal(code: u32, p: [V3; 3]) -> Option<V3> {
    if code & DIRECTION == 0 {
        return None;
    }
    let ([edge, side, up], area) = axes(p)?;
    let local = unit(unpack(code))?;
    Some(std::array::from_fn(|k| (edge[k] * local[0] + side[k] * local[1] + up[k] * local[2]) * area))
}

/// The corner, the next one and the one after that.
fn around(geom: &GeometryStore, corner: usize) -> [V3; 3] {
    let first = corner / 3 * 3;
    [0, 1, 2].map(|step| geom.vertex_pos(geom.tri_indices[first + (corner - first + step) % 3]))
}

/// The corners at every vertex: those of `v` are `list[starts[v]..starts[v + 1]]`.
struct CornersOfVertices {
    starts: Vec<u32>,
    list: Vec<u32>,
}

impl CornersOfVertices {
    fn of(geom: &GeometryStore) -> Self {
        let mut starts = vec![0u32; geom.vertex_count() + 1];
        geom.tri_indices.iter().for_each(|&v| starts[v as usize + 1] += 1);
        for v in 0..geom.vertex_count() {
            starts[v + 1] += starts[v];
        }
        let mut next = starts.clone();
        let n = geom.tri_indices.len();
        let mut list: Vec<u32> = Vec::with_capacity(n);
        // SAFETY: `u32` is Copy and every index `0..n` is written once in the loop below.
        unsafe { list.set_len(n) };
        for (corner, &v) in (0u32..).zip(&geom.tri_indices) {
            list[next[v as usize] as usize] = corner;
            next[v as usize] += 1;
        }
        Self { starts, list }
    }

    #[inline]
    fn corners_of(&self, v: usize) -> &[u32] {
        &self.list[self.starts[v] as usize..self.starts[v + 1] as usize]
    }

    /// Runs `visit` for chunks of vertex ranges on several threads.
    fn each_chunk(&self, visit: impl Fn(usize, usize) + Sync) {
        parallel_for(self.starts.len() - 1, 1024, visit);
    }
}

/// A list whose places are written by several threads, each place by one of them.
struct Places<T>(*mut T);

// SAFETY: see `put`.
unsafe impl<T: Send> Sync for Places<T> {}

impl<T> Places<T> {
    /// # Safety
    /// `at` is within the list, and no other thread touches that place meanwhile.
    unsafe fn put(&self, at: u32, value: T) {
        unsafe { *self.0.add(at as usize) = value };
    }
}

/// The unit normal of every triangle corner, and zeros for corners without one of their own.
fn normals_of(geom: &GeometryStore, codes: &[u32]) -> Vec<V3> {
    let mut out: Vec<V3> = Vec::with_capacity(codes.len());
    // SAFETY: `V3` is `Copy`; every corner `0..codes.len()` belongs to one vertex in `cov` and is written below.
    unsafe { out.set_len(codes.len()) };
    let places = Places(out.as_mut_ptr());
    let cov = CornersOfVertices::of(geom);
    cov.each_chunk(|first, last| {
        let mut sums = [[0.0f32; 3]; GROUPS];
        for v in first..last {
            let corners = cov.corners_of(v);
            let mut max_group = 0usize;
            for &corner in corners {
                let code = codes[corner as usize];
                let Some(normal) = weighted_normal(code, around(geom, corner as usize)) else {
                    // SAFETY: every corner belongs to one vertex.
                    unsafe { places.put(corner, [0.0; 3]) };
                    continue;
                };
                let group = (code >> (2 * HALF_BITS)) as usize;
                match group {
                    // SAFETY: every corner belongs to one vertex.
                    0 => unsafe { places.put(corner, unit(normal).unwrap_or_default()) },
                    group => {
                        if group > max_group {
                            max_group = group;
                        }
                        let sum = &mut sums[group];
                        sum[0] += normal[0];
                        sum[1] += normal[1];
                        sum[2] += normal[2];
                    }
                }
            }
            if max_group != 0 {
                for &corner in corners {
                    let code = codes[corner as usize];
                    let group = (code >> (2 * HALF_BITS)) as usize;
                    if group != 0 && code & DIRECTION != 0 {
                        // SAFETY: as above.
                        unsafe { places.put(corner, unit(sums[group]).unwrap_or_default()) };
                    }
                }
                for sum in &mut sums[1..=max_group] {
                    *sum = [0.0; 3];
                }
            }
        }
    });
    out
}

/// The numbers for the normals of all triangle corners. A corner with a zero normal gets none.
fn codes_for(geom: &GeometryStore, normals: &[V3]) -> Vec<u32> {
    let mut codes: Vec<u32> = Vec::with_capacity(normals.len());
    // SAFETY: `u32` is `Copy`; every corner `0..normals.len()` belongs to one vertex in `cov` and is written below.
    unsafe { codes.set_len(normals.len()) };
    let places = Places(codes.as_mut_ptr());
    let cov = CornersOfVertices::of(geom);
    cov.each_chunk(|first, last| {
        // Reused per-chunk scratch buffers to avoid 3 heap allocations per vertex.
        let mut found: Vec<(V3, u32)> = Vec::new();
        let mut own: Vec<(u32, u32, usize)> = Vec::new();
        let mut groups: Vec<u32> = Vec::new();
        for v in first..last {
            let corners = cov.corners_of(v);
            found.clear();
            own.clear();
            for &corner in corners {
                let (Some(normal), Some((axes, _))) = (unit(normals[corner as usize]), axes(around(geom, corner as usize))) else {
                    // SAFETY: every corner belongs to one vertex.
                    unsafe { places.put(corner, 0) };
                    continue;
                };
                let at = found.iter().position(|(other, _)| dot(*other, normal) > SAME).unwrap_or(found.len());
                if at == found.len() {
                    found.push((normal, 0));
                }
                found[at].1 += 1;
                own.push((corner, pack(axes.map(|axis| dot(axis, normal))), at));
            }
            let mut next = 0;
            groups.clear();
            groups.extend(found.iter().map(|&(_, count)| {
                next += u32::from(count > 1);
                if count > 1 && (next as usize) < GROUPS { next } else { 0 }
            }));
            for &(corner, direction, at) in &own {
                // SAFETY: every corner belongs to one vertex.
                unsafe { places.put(corner, direction | groups[at] << (2 * HALF_BITS)) };
            }
        }
    });
    codes
}

/// The numbers of a mesh, if any of its corners has a normal of its own.
pub(crate) fn codes<'a>(geom: &GeometryStore, attrs: &'a AttributeStore) -> Option<&'a [u32]> {
    attrs.get_u32(AttrDomain::Corner, semantic::OWN_NORMAL).filter(|codes| !codes.is_empty() && codes.len() == geom.tri_indices.len())
}

/// The normals of all triangle corners, zeros where a corner has none of its own. None if no corner has one.
pub(crate) fn read(geom: &GeometryStore, attrs: &AttributeStore) -> Option<Vec<V3>> {
    codes(geom, attrs).map(|codes| normals_of(geom, codes))
}

fn store(attrs: &mut AttributeStore, codes: Vec<u32>) {
    if codes.iter().any(|&code| code != 0) {
        attrs.set_column(AttrDomain::Corner, semantic::OWN_NORMAL, AttrColumn::U32(codes));
    } else {
        forget(attrs);
    }
}

/// Gives triangle corners these normals, and those with a zero normal none.
pub(crate) fn write(geom: &GeometryStore, attrs: &mut AttributeStore, normals: &[V3]) {
    if normals.len() == geom.tri_indices.len() {
        store(attrs, codes_for(geom, normals));
    }
}

/// Takes the normals of its own from the mesh: its shading follows from its angles again.
pub(crate) fn forget(attrs: &mut AttributeStore) {
    attrs.remove(AttrDomain::Corner, semantic::OWN_NORMAL);
}

/// Takes them from the triangles that `picked` names by their number.
pub(crate) fn forget_triangles(attrs: &mut AttributeStore, picked: impl Fn(usize) -> bool) {
    let Some(AttrColumn::U32(codes)) = attrs.get_mut(AttrDomain::Corner, semantic::OWN_NORMAL) else { return };
    codes.chunks_exact_mut(3).enumerate().filter(|(t, _)| picked(*t)).for_each(|(_, codes)| codes.fill(0));
    if codes.iter().all(|&code| code == 0) {
        forget(attrs);
    }
}

/// Keeps the normals that a mesh was read with, unless it looks the same without.
pub(crate) fn keep_imported(mesh: &mut Mesh, normals: &[V3]) {
    forget(&mut mesh.attrs);
    if normals.len() != mesh.geom.tri_indices.len() || normals.iter().all(|n| *n == [0.0; 3]) {
        return;
    }
    let shaded = mesh.shown_corner_normals();
    let differs = |(own, shaded): (&V3, &V3)| unit(*own).is_some_and(|own| dot(own, *shaded) < AS_SHADED);
    if normals.iter().zip(&shaded).any(differs) {
        write(&mesh.geom, &mut mesh.attrs, normals);
    }
}

/// For every corner of the triangles `new` the corner of the same triangle in `old`, or [`NONE`]. Two are the same if the
/// names of their corners are, in this order from any corner on. `now` names the vertices of `old`, `was` those of `new`,
/// and [`NONE`] is no name.
pub(crate) fn same_triangles(old: &[u32], now: impl Fn(u32) -> u32, new: &[u32], was: impl Fn(u32) -> u32) -> Vec<u32> {
    // The names from the lowest on, and the place of that corner.
    let named = |t: usize, names: [u32; 3]| {
        if names[0] == NONE || names[1] == NONE || names[2] == NONE {
            return None;
        }
        let first = if names[0] <= names[1] && names[0] <= names[2] {
            0
        } else if names[1] <= names[2] {
            1
        } else {
            2
        };
        let rot = match first {
            0 => names,
            1 => [names[1], names[2], names[0]],
            _ => [names[2], names[0], names[1]],
        };
        Some((rot, (t * 3 + first) as u32))
    };
    let turn = |corner: u32, by: u32| corner / 3 * 3 + (corner % 3 + by) % 3;
    let mut old_named: Vec<([u32; 3], u32)> = Vec::with_capacity(old.len() / 3);
    let mut max_first = 0u32;
    for (t, tri) in old.chunks_exact(3).enumerate() {
        if let Some((names, at)) = named(t, [now(tri[0]), now(tri[1]), now(tri[2])]) {
            if names[0] > max_first {
                max_first = names[0];
            }
            old_named.push((names, at));
        }
    }
    let mut from = vec![NONE; new.len()];
    if old_named.is_empty() {
        return from;
    }
    let bucket_cap = (old.len().saturating_mul(2)).max(4096);
    if (max_first as usize) < bucket_cap {
        let nb = max_first as usize + 1;
        let mut deg = vec![0u32; nb];
        for &(names, _) in &old_named {
            deg[names[0] as usize] += 1;
        }
        let mut off = vec![0usize; nb + 1];
        for b in 0..nb {
            off[b + 1] = off[b] + deg[b] as usize;
        }
        let total = off[nb];
        let mut entries: Vec<(u32, u32, u32)> = Vec::with_capacity(total);
        // SAFETY: Every slot in `0..total` is written once below via `cursor`.
        unsafe { entries.set_len(total); }
        let mut cursor = off[..nb].to_vec();
        for &(names, at) in &old_named {
            let b = names[0] as usize;
            let pos = cursor[b];
            cursor[b] = pos + 1;
            entries[pos] = (names[1], names[2], at);
        }
        for (t, tri) in new.chunks_exact(3).enumerate() {
            let Some((names, at)) = named(t, [was(tri[0]), was(tri[1]), was(tri[2])]) else { continue };
            let b = names[0] as usize;
            if b >= nb {
                continue;
            }
            // Reverse scan matches HashMap's last-insert-wins semantics on duplicate triangles.
            let Some(&(_, _, source)) = entries[off[b]..off[b + 1]]
                .iter()
                .rev()
                .find(|&&(n1, n2, _)| n1 == names[1] && n2 == names[2])
            else {
                continue;
            };
            for k in 0..3 {
                from[turn(at, k) as usize] = turn(source, k);
            }
        }
        return from;
    }
    let mut known: DetHashMap<[u32; 3], u32> = det_map_with_capacity(old_named.len());
    for (names, at) in old_named {
        known.insert(names, at);
    }
    for (t, tri) in new.chunks_exact(3).enumerate() {
        let Some((names, at)) = named(t, [was(tri[0]), was(tri[1]), was(tri[2])]) else { continue };
        let Some(&source) = known.get(&names) else { continue };
        for k in 0..3 {
            from[turn(at, k) as usize] = turn(source, k);
        }
    }
    from
}

/// The normals of a mesh before an edit that makes its triangles anew.
pub(crate) struct Before {
    codes: Vec<u32>,
    normals: Vec<V3>,
    tris: Vec<u32>,
}

impl Before {
    pub(crate) fn of(geom: &GeometryStore, attrs: &AttributeStore) -> Option<Self> {
        let codes = codes(geom, attrs)?.to_vec();
        Some(Self { normals: normals_of(geom, &codes), codes, tris: geom.tri_indices.clone() })
    }

    /// Hands the normals to the triangles that are still there. `now` gives the name of an old vertex and `was` that of
    /// a new one: a triangle is still there if the names of its corners are. [`NONE`] is no name. A triangle that is
    /// not may take the normals of other corners, which `instead` finds: old ones, by corner.
    pub(crate) fn hand_on(
        &self,
        geom: &GeometryStore,
        attrs: &mut AttributeStore,
        now: impl Fn(u32) -> u32,
        was: impl Fn(u32) -> u32,
        instead: impl Fn(usize) -> Option<[u32; 3]>,
    ) {
        let mut from = same_triangles(&self.tris, now, &geom.tri_indices, was);
        let moved: Vec<u32> = from.iter().map(|&corner| self.codes.get(corner as usize).copied().unwrap_or(0)).collect();
        for (t, corners) in from.chunks_exact_mut(3).enumerate().filter(|(_, corners)| corners[0] == NONE) {
            if let Some(others) = instead(t) {
                corners.copy_from_slice(&others);
            }
        }
        // Corners that shared a normal still do, unless they no longer share the vertex.
        let key = |corner: usize| {
            let source = from[corner] as usize;
            let group = self.codes[source] >> (2 * HALF_BITS);
            (geom.tri_indices[corner], self.tris[source], if group == 0 { GROUPS as u32 + source as u32 } else { group })
        };
        let kept: Vec<(usize, (u32, u32, u32))> = (0..from.len()).filter(|&corner| from[corner] != NONE).map(|corner| (corner, key(corner))).collect();
        let mut sums: DetHashMap<(u32, u32, u32), V3> = det_map_with_capacity(kept.len());
        let own = |corner: usize| {
            let twice_area = || axes(around(geom, corner)).map(|(_, area)| self.normals[from[corner] as usize].map(|n| n * area));
            weighted_normal(moved[corner], around(geom, corner)).or_else(twice_area).unwrap_or_default()
        };
        for &(corner, k) in &kept {
            sums.entry(k).or_default().iter_mut().zip(own(corner)).for_each(|(sum, n)| *sum += n);
        }
        let mut normals = vec![[0.0; 3]; from.len()];
        for (corner, k) in kept {
            normals[corner] = unit(sums[&k]).unwrap_or_default();
        }
        write(geom, attrs, &normals);
    }
}

#[cfg(test)]
#[path = "own_normals_tests.rs"]
mod tests;
