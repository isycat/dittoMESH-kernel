//! Matching low-poly and high-poly parts by name (`_low` / `_high`) and placing sibling occluders in the target's space.

use std::collections::HashMap;
use std::ops::Deref;

use crate::attr::{AttrColumn, AttrDomain, AttrType, semantic};
use crate::data_transfer::apply_mesh_transform;
use crate::geometry::GeometryStore;
use crate::scene::Mesh;
use crate::viewport::{invert_mat4, mul_mat4};

/// How low-poly parts and meshes pair with high-poly sources during baking.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BakeMatchMode {
    /// Every low-poly texel casts against all supplied high-poly geometry together.
    #[default]
    All,
    /// Each low-poly part casts only against high-poly parts sharing its base name (`_low` / `_high`).
    ByName,
}

impl BakeMatchMode {
    pub const fn from_u32(value: u32) -> Self {
        if value == 1 { Self::ByName } else { Self::All }
    }
}

/// Which parts may cast ambient occlusion and bent-normal shadows onto a baked part.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BakeAoOcclusion {
    /// All high-poly parts and nearby sibling occluders block occlusion rays.
    #[default]
    Always,
    /// Only the part's own matched high-poly surface blocks occlusion rays.
    OnlySameName,
}

impl BakeAoOcclusion {
    pub const fn from_u32(value: u32) -> Self {
        if value == 1 { Self::OnlySameName } else { Self::Always }
    }
}

/// Role implied by a mesh or part name suffix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NameRole {
    Low,
    High,
    Cage,
    Plain,
}

/// Borrowed or transformed copy of a mesh, avoiding copies whenever transforms already match.
pub(crate) enum MaybeOwnedMesh<'a> {
    Borrowed(&'a Mesh),
    Owned(Mesh),
}

impl Deref for MaybeOwnedMesh<'_> {
    type Target = Mesh;

    fn deref(&self) -> &Mesh {
        match self {
            Self::Borrowed(mesh) => mesh,
            Self::Owned(mesh) => mesh,
        }
    }
}

/// Parses a mesh or part name into a lower-cased stem and its `_low` / `_high` role.
///
/// Recognizes `_low`, `_high`, `_lo`, `_hi`, `_lp`, `_hp`, optional `poly` (`Low-Poly`, `High Poly`),
/// optional Blender-style numeric suffixes (`.001`, `_001`), and camelCase `Low` / `High` boundaries
/// while leaving ordinary words such as `"halo"` or `"solo"` untouched.
pub fn parse_part_name(name: &str) -> (String, NameRole) {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return (String::new(), NameRole::Plain);
    }
    let without_num = strip_numeric_suffix(trimmed);
    let without_poly = strip_poly_suffix(without_num);

    if let Some((stem, role)) = strip_role_token(without_poly) {
        let clean_stem = trim_trailing_separators(stem);
        if !clean_stem.is_empty() {
            return (clean_stem.to_ascii_lowercase(), role);
        }
    }
    (trimmed.to_ascii_lowercase(), NameRole::Plain)
}

/// Whether `low_name` pairs with `high_name` for transfer baking.
///
/// When `allow_same_plain` is true (parts inside an already-paired low/high file), two non-high parts with
/// identical stems (for example `head` in `hero_low.glb` and `head` in `hero_high.glb`) also pair.
pub fn parts_match(low_name: &str, high_name: &str, allow_same_plain: bool) -> bool {
    let (low_stem, low_role) = parse_part_name(low_name);
    let (high_stem, high_role) = parse_part_name(high_name);
    if low_stem.is_empty() || low_stem != high_stem {
        return false;
    }
    match (low_role, high_role) {
        (NameRole::High | NameRole::Cage, _) | (_, NameRole::Cage) => false,
        (_, NameRole::High) => true,
        (_, _) => allow_same_plain,
    }
}

/// Whether `cage_name` is a `_cage` mesh belonging to `low_name`.
pub fn cage_matches(low_name: &str, cage_name: &str) -> bool {
    let (low_stem, low_role) = parse_part_name(low_name);
    let (cage_stem, cage_role) = parse_part_name(cage_name);
    !low_stem.is_empty()
        && low_stem == cage_stem
        && matches!(low_role, NameRole::Low | NameRole::Plain)
        && cage_role == NameRole::Cage
}

fn is_sep(b: u8) -> bool {
    matches!(b, b' ' | b'_' | b'-' | b'.')
}

fn trim_trailing_separators(s: &str) -> &str {
    s.trim_end_matches(|c: char| matches!(c, ' ' | '_' | '-' | '.'))
}

fn strip_numeric_suffix(s: &str) -> &str {
    let bytes = s.as_bytes();
    let mut end = bytes.len();
    while end > 0 && bytes[end - 1].is_ascii_digit() {
        end -= 1;
    }
    if end < bytes.len() && end > 0 && matches!(bytes[end - 1], b'.' | b'_') {
        &s[..end - 1]
    } else {
        s
    }
}

fn strip_poly_suffix(s: &str) -> &str {
    let bytes = s.as_bytes();
    if bytes.len() < 5 {
        return s;
    }
    let tail = &s[bytes.len() - 4..];
    if !tail.eq_ignore_ascii_case("poly") {
        return s;
    }
    let before = &s[..bytes.len() - 4];
    let stripped = before.trim_end_matches(|c: char| matches!(c, ' ' | '_' | '-'));
    if stripped.len() < before.len() || has_role_ending(stripped) {
        stripped
    } else {
        s
    }
}

fn has_role_ending(s: &str) -> bool {
    strip_role_token(s).is_some()
}

fn strip_role_token(s: &str) -> Option<(&str, NameRole)> {
    const TOKENS: [(&str, NameRole, bool); 7] = [
        ("high", NameRole::High, true),
        ("cage", NameRole::Cage, true),
        ("low", NameRole::Low, true),
        ("hi", NameRole::High, false),
        ("lo", NameRole::Low, false),
        ("hp", NameRole::High, false),
        ("lp", NameRole::Low, false),
    ];
    let bytes = s.as_bytes();
    for (token, role, allow_camel) in TOKENS {
        let len = token.len();
        if bytes.len() <= len {
            continue;
        }
        let split = bytes.len() - len;
        let tail = &s[split..];
        if !tail.eq_ignore_ascii_case(token) {
            continue;
        }
        let prev = bytes[split - 1];
        let camel = allow_camel && prev.is_ascii_lowercase() && bytes[split].is_ascii_uppercase();
        if is_sep(prev) || camel {
            return Some((&s[..split], role));
        }
    }
    None
}

/// Transforms `other` into `low`'s local space without checking overlap.
/// Returns `Borrowed` when both meshes already share the exact same transform.
pub(crate) fn in_low_space<'a>(low: &Mesh, other: &'a Mesh) -> Option<MaybeOwnedMesh<'a>> {
    if low.transform == other.transform {
        return Some(MaybeOwnedMesh::Borrowed(other));
    }
    let to_low = mul_mat4(&invert_mat4(&low.transform)?, &other.transform);
    let mut placed = Mesh::from_parts(other.name.clone(), other.geom.clone_for_undo(), None);
    placed.attrs = other.attrs.clone();
    placed.imported_parts = other.imported_parts.clone();
    placed.transform = to_low;
    apply_mesh_transform(&mut placed);
    placed.ensure_ray_bvh();
    Some(MaybeOwnedMesh::Owned(placed))
}

/// Places a sibling occluder in `low`'s local space if its bounds lie within `reach` of `low`'s AABB.
pub(crate) fn nearby_occluder<'a>(low: &Mesh, other: &'a Mesh, reach: f32) -> Option<MaybeOwnedMesh<'a>> {
    let placed = in_low_space(low, other)?;
    let (a, b) = (&low.geom.aabb, &placed.geom.aabb);
    if (0..3).any(|k| a.min[k] - reach > b.max[k] || b.min[k] > a.max[k] + reach) {
        return None;
    }
    Some(placed)
}

/// Combines one or more high-poly meshes (already in `low`'s local space) into a single mesh with BVH.
pub(crate) fn merge_high_meshes(name: &str, meshes: &[&Mesh]) -> Mesh {
    let total_verts: usize = meshes.iter().map(|m| m.geom.vertex_count()).sum();
    let total_indices: usize = meshes.iter().map(|m| m.geom.tri_indices.len()).sum();
    let total_tris: usize = meshes.iter().map(|m| m.geom.tri_count()).sum();

    let mut geom = GeometryStore::default();
    geom.px.reserve(total_verts);
    geom.py.reserve(total_verts);
    geom.pz.reserve(total_verts);
    geom.nx.reserve(total_verts);
    geom.ny.reserve(total_verts);
    geom.nz.reserve(total_verts);
    geom.tri_indices.reserve(total_indices);
    geom.tri_to_face.reserve(total_tris);

    let mut face_groups: Vec<i32> = Vec::new();
    let any_groups = meshes.iter().any(|m| m.attrs.get(AttrDomain::Face, semantic::FACE_SET).is_some());
    let mut face_offset = 0u32;

    for mesh in meshes {
        let base_v = geom.px.len() as u32;
        geom.px.extend_from_slice(&mesh.geom.px);
        geom.py.extend_from_slice(&mesh.geom.py);
        geom.pz.extend_from_slice(&mesh.geom.pz);
        geom.nx.extend_from_slice(&mesh.geom.nx);
        geom.ny.extend_from_slice(&mesh.geom.ny);
        geom.nz.extend_from_slice(&mesh.geom.nz);
        geom.tri_indices.extend(mesh.geom.tri_indices.iter().map(|&idx| idx + base_v));

        let mesh_faces = mesh.geom.tri_to_face.iter().copied().max().map_or(0, |f| f + 1).max(mesh.geom.tri_count() as u32);
        if mesh.geom.tri_to_face.len() == mesh.geom.tri_count() {
            geom.tri_to_face.extend(mesh.geom.tri_to_face.iter().map(|&f| f + face_offset));
        } else {
            geom.tri_to_face.extend((0..mesh.geom.tri_count() as u32).map(|t| t + face_offset));
        }

        if any_groups {
            if let Some(AttrColumn::I32(groups)) = mesh.attrs.get(AttrDomain::Face, semantic::FACE_SET) {
                for f in 0..mesh_faces as usize {
                    face_groups.push(groups.get(f).copied().unwrap_or(0));
                }
            } else {
                face_groups.resize(face_groups.len() + mesh_faces as usize, 0);
            }
        }
        face_offset += mesh_faces;
    }

    geom.recompute_aabb();
    let mut merged = Mesh::from_parts(name, geom, None);
    if any_groups && !face_groups.is_empty() {
        if let AttrColumn::I32(dst) =
            merged.attrs.ensure_column(AttrDomain::Face, semantic::FACE_SET, AttrType::I32, face_groups.len())
        {
            *dst = face_groups;
        }
    }
    merged.ensure_ray_bvh();
    merged
}

/// Maps each low-poly triangle to its `imported_parts` index, or `u32::MAX` when parts are absent or invalid.
pub(crate) fn low_triangle_parts(low: &Mesh) -> Option<Vec<u32>> {
    if low.imported_parts.len() <= 1 || low.geom.tri_to_face.len() != low.geom.tri_count() {
        return None;
    }
    let max_end = low.imported_parts.iter().map(|p| p.faces.end).max().unwrap_or(0);
    let mut face_to_part = vec![u32::MAX; max_end];
    for (part_idx, part) in low.imported_parts.iter().enumerate() {
        let p = part_idx as u32;
        for f in part.faces.clone() {
            face_to_part[f] = p;
        }
    }
    let tri_part = low
        .geom
        .tri_to_face
        .iter()
        .map(|&face| face_to_part.get(face as usize).copied().unwrap_or(u32::MAX))
        .collect();
    Some(tri_part)
}

/// Collects candidate named high-poly meshes: splitting any `imported_parts` inside each high-poly mesh
/// into individual part meshes (with `ray_bvh` ready), or keeping the whole mesh as one candidate.
pub(crate) fn expand_high_candidates<'a>(low: &Mesh, highs: &[&'a Mesh]) -> Vec<(String, MaybeOwnedMesh<'a>)> {
    let mut candidates = Vec::new();
    for &high in highs {
        let placed = super::placed_over(low, high).map(MaybeOwnedMesh::Owned).unwrap_or(MaybeOwnedMesh::Borrowed(high));
        if let Some(split) = placed.split_imported_parts() {
            for mut part in split {
                part.geom.recompute_normals_full();
                part.geom.recompute_aabb();
                part.ensure_ray_bvh();
                let part_name = part.name.clone();
                candidates.push((part_name, MaybeOwnedMesh::Owned(part)));
            }
        } else {
            let mesh_name = high.name.clone();
            candidates.push((mesh_name, placed));
        }
    }
    candidates
}

/// Pairs each of `low.imported_parts` with its matching high-poly candidate indices.
pub(crate) fn pair_low_parts(low: &Mesh, candidate_names: &[&str], allow_same_plain: bool) -> Vec<Vec<usize>> {
    let mut by_stem: HashMap<String, Vec<(usize, NameRole)>> = HashMap::new();
    for (idx, &name) in candidate_names.iter().enumerate() {
        let (stem, role) = parse_part_name(name);
        if !stem.is_empty() {
            by_stem.entry(stem).or_default().push((idx, role));
        }
    }
    low.imported_parts
        .iter()
        .map(|part| {
            let (stem, low_role) = parse_part_name(&part.name);
            if stem.is_empty() || low_role == NameRole::High {
                return Vec::new();
            }
            let Some(entries) = by_stem.get(&stem) else { return Vec::new() };
            let explicit_high: Vec<usize> = entries.iter().filter(|(_, r)| *r == NameRole::High).map(|(i, _)| *i).collect();
            if !explicit_high.is_empty() {
                explicit_high
            } else if allow_same_plain {
                entries.iter().filter(|(_, r)| *r != NameRole::High).map(|(i, _)| *i).collect()
            } else {
                Vec::new()
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_common_low_high_conventions_without_mangling_plain_words() {
        assert_eq!(parse_part_name("Barrel_low"), ("barrel".into(), NameRole::Low));
        assert_eq!(parse_part_name("Barrel_high"), ("barrel".into(), NameRole::High));
        assert_eq!(parse_part_name("Rock High-Poly"), ("rock".into(), NameRole::High));
        assert_eq!(parse_part_name("Rock Low-Poly"), ("rock".into(), NameRole::Low));
        assert_eq!(parse_part_name("rock_hp.001"), ("rock".into(), NameRole::High));
        assert_eq!(parse_part_name("Rock_LP"), ("rock".into(), NameRole::Low));
        assert_eq!(parse_part_name("ArmorHigh"), ("armor".into(), NameRole::High));
        assert_eq!(parse_part_name("ArmorLow"), ("armor".into(), NameRole::Low));
        assert_eq!(parse_part_name("high"), ("high".into(), NameRole::Plain));
        assert_eq!(parse_part_name("halo"), ("halo".into(), NameRole::Plain));
        assert_eq!(parse_part_name("solo"), ("solo".into(), NameRole::Plain));
        assert_eq!(parse_part_name("bellow"), ("bellow".into(), NameRole::Plain));
    }

    #[test]
    fn pairs_matching_stems_and_rejects_unrelated_or_high_targets() {
        assert!(parts_match("Barrel_low", "Barrel_high", false));
        assert!(parts_match("Barrel", "Barrel_high", false));
        assert!(parts_match("Barrel_LP", "barrel_hp.002", false));
        assert!(!parts_match("Barrel_low", "Lid_high", false));
        assert!(!parts_match("Barrel_high", "Barrel_high", false));
        assert!(!parts_match("Barrel_low", "Barrel", false));
        assert!(parts_match("Barrel", "Barrel", true));
    }
}
