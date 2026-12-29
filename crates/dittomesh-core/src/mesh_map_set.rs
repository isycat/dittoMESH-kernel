//! The maps baked for a material stack: which are there, where they come from and how long they are good.

use super::*;
use crate::mesh_bake::{
    BAKE_MAP_FACE_GROUPS, BakeSettings, MatchedBakeSettings, bake_maps, bake_maps_matched_with_cage, ready_for_own_maps,
};

/// Rays per texel when maps are baked again without being asked for.
const RAYS: u32 = 8;
const SEAM_DILATION: u32 = 4;

/// The maps that a mesh can bake from itself and masks and effects read.
const OWN: [(MeshMapKind, u32); 7] = [
    (MeshMapKind::AmbientOcclusion, BAKE_MAP_AO),
    (MeshMapKind::Curvature, BAKE_MAP_CURVATURE),
    (MeshMapKind::WorldNormal, BAKE_MAP_WORLD_NORMAL),
    (MeshMapKind::BentNormal, BAKE_MAP_BENT_NORMAL),
    (MeshMapKind::Thickness, BAKE_MAP_THICKNESS),
    (MeshMapKind::Position, BAKE_MAP_POSITION),
    (MeshMapKind::IdMap, BAKE_MAP_ID),
];

impl MaterialLayerStack {
    /// Bakes every map but tangent normals from the mesh itself and takes them in place of all others.
    pub fn bake_own_mesh_maps(&mut self, mesh: &mut Mesh, ao_rays: u32, seam_dilation_px: u32) {
        let groups = self.mesh_maps.contains_key(&MeshMapKind::FaceGroups);
        self.keep_mesh_maps_for_undo();
        self.mesh_maps.clear();
        let all = OWN.iter().fold(0, |mask, (_, bit)| mask | bit) | if groups { BAKE_MAP_FACE_GROUPS } else { 0 };
        self.bake_from_itself(mesh, ao_rays, seam_dilation_px, all);
    }

    /// Bakes the maps that masks and effects read from the mesh itself, where there is none yet. Those that are there stay, since
    /// they may come from a high-poly mesh. Returns how many were baked.
    pub fn bake_missing_mesh_maps(&mut self, mesh: &mut Mesh, ao_rays: u32, seam_dilation_px: u32) -> u32 {
        let missing = OWN.iter().filter(|(kind, _)| !self.mesh_maps.contains_key(kind)).fold(0, |mask, (_, bit)| mask | bit);
        if missing != 0 {
            self.bake_from_itself(mesh, ao_rays, seam_dilation_px, missing);
        }
        missing.count_ones()
    }

    /// Bakes which face group each texel belongs to, for masks that follow the groups. No other map changes.
    pub fn bake_face_groups(&mut self, mesh: &mut Mesh) {
        self.bake_from_itself(mesh, 1, SEAM_DILATION, BAKE_MAP_FACE_GROUPS);
    }

    /// Makes the maps that the mesh baked from itself anew, for another surface or UV layout.
    pub(crate) fn bake_mesh_maps_again(&mut self, mesh: &mut Mesh) {
        let kinds = OWN.iter().copied().chain([(MeshMapKind::FaceGroups, BAKE_MAP_FACE_GROUPS)]);
        let own = kinds.filter(|(kind, _)| self.mesh_maps.get(kind).is_some_and(|map| map.own)).fold(0, |mask, (_, bit)| mask | bit);
        if own != 0 {
            self.bake_from_itself(mesh, RAYS, SEAM_DILATION, own);
        }
    }

    fn bake_from_itself(&mut self, mesh: &mut Mesh, ao_rays: u32, seam_dilation_px: u32, mask: u32) {
        ready_for_own_maps(mesh, mask);
        let maps = self.bake_maps_of(mesh, None, 0.0, ao_rays, seam_dilation_px, mask);
        self.take_baked_maps(maps, false, true);
    }

    /// Bakes the maps in `mask` (`BAKE_MAP_*`) at the size of this stack, as [`bake_from_highpoly_udim`] does. Finds the triangles
    /// of each part of the texture through the map that brushes use, so nothing is looked up twice.
    pub fn bake_maps_of(
        &mut self,
        low: &Mesh,
        high: Option<&Mesh>,
        cage_extrusion: f32,
        ao_rays: u32,
        seam_dilation_px: u32,
        mask: u32,
    ) -> HashMap<MeshMapKind, Tex2D> {
        self.ensure_cached_tri_uvs(low);
        let (size, udims) = ((self.width, self.height), (self.udim_cols, self.udim_rows));
        let index = self.surface.index(&surface_dabs::uv_mesh(low, &self.cached_tri_uvs, size, udims));
        let settings = BakeSettings { cage_extrusion, ao_rays, seam_dilation_px, map_mask: mask, flip_green: false };
        let cached = (!self.cached_tri_uvs.is_empty()).then_some(self.cached_tri_uvs.as_slice());
        bake_maps(low, high, cached, index, size, udims, &settings)
    }

    /// Bakes the maps in `settings.map_mask` at the size of this stack with name-matched parts and AO occluders.
    pub fn bake_maps_matched(
        &mut self,
        low: &Mesh,
        highs: &[&Mesh],
        occluders: &[&Mesh],
        settings: &MatchedBakeSettings,
    ) -> HashMap<MeshMapKind, Tex2D> {
        self.bake_maps_matched_with_cage(low, highs, occluders, None, settings)
    }

    /// Bakes the maps in `settings.map_mask` with name-matched parts, AO occluders, and an optional custom cage mesh.
    pub fn bake_maps_matched_with_cage(
        &mut self,
        low: &Mesh,
        highs: &[&Mesh],
        occluders: &[&Mesh],
        cage: Option<&Mesh>,
        settings: &MatchedBakeSettings,
    ) -> HashMap<MeshMapKind, Tex2D> {
        self.ensure_cached_tri_uvs(low);
        let (size, udims) = ((self.width, self.height), (self.udim_cols, self.udim_rows));
        let index = self.surface.index(&surface_dabs::uv_mesh(low, &self.cached_tri_uvs, size, udims));
        let cached = (!self.cached_tri_uvs.is_empty()).then_some(self.cached_tri_uvs.as_slice());
        bake_maps_matched_with_cage(low, highs, occluders, cage, cached, index, size, udims, settings)
    }

    /// Takes over the maps of a bake: in place of all others when it was a `whole` one, and as the mesh's `own` if no other mesh gave them.
    /// The face groups stay, for a high-poly mesh has others.
    pub fn take_baked_maps(&mut self, maps: HashMap<MeshMapKind, Tex2D>, whole: bool, own: bool) {
        self.keep_mesh_maps_for_undo();
        if whole {
            self.mesh_maps.retain(|kind, _| *kind == MeshMapKind::FaceGroups);
        }
        let kinds: Vec<_> = maps.keys().copied().collect();
        self.merge_mesh_maps(maps);
        for kind in kinds {
            if let Some(map) = self.mesh_maps.get_mut(&kind) {
                // Baking again leaves these two out.
                map.own = own && !matches!(kind, MeshMapKind::TangentNormal | MeshMapKind::Height);
            }
        }
    }

    pub fn set_mesh_maps(&mut self, maps: HashMap<MeshMapKind, Tex2D>) {
        self.keep_mesh_maps_for_undo();
        self.mesh_maps.clear();
        self.merge_mesh_maps(maps);
    }

    pub fn merge_mesh_maps(&mut self, maps: HashMap<MeshMapKind, Tex2D>) {
        self.keep_mesh_maps_for_undo();
        let (w, h) = (self.width, self.height);
        for (kind, map) in maps {
            let map = match kind {
                _ if (map.width, map.height) == (w, h) => map,
                _ if kind.holds_ids() => resample_nearest(&map, w, h),
                _ => resample_tex(&map, w, h),
            };
            self.mesh_maps.insert(kind, map.into());
        }
        self.mesh_maps_changed();
    }

    /// The compositor reads mesh maps by texel, so they have the size of the texture set.
    pub(super) fn fit_mesh_maps(&mut self) {
        let size = (self.width, self.height);
        if self.mesh_maps.values().any(|map| (map.width, map.height) != size) {
            let own: Vec<_> = self.mesh_maps.iter().filter(|(_, map)| map.own).map(|(&kind, _)| kind).collect();
            let maps = std::mem::take(&mut self.mesh_maps);
            self.merge_mesh_maps(maps.into_iter().map(|(kind, map)| (kind, map.to_tex2d())).collect());
            for kind in own {
                if let Some(map) = self.mesh_maps.get_mut(&kind) {
                    map.own = true;
                }
            }
        }
    }

    /// Replaces the maps that did not come from the mesh itself, and so cannot be baked again.
    pub(crate) fn move_foreign_maps(&mut self, moved: impl Fn(MeshMapKind, &BakedMap) -> BakedMap) {
        if self.mesh_maps.values().all(|map| map.own) {
            return;
        }
        self.keep_mesh_maps_for_undo();
        self.mesh_maps.iter_mut().filter(|(_, map)| !map.own).for_each(|(&kind, map)| *map = moved(kind, map));
        self.mesh_maps_changed();
    }

    /// Whether a high-poly mesh gave the surface normals, which have to turn with the UVs.
    pub(crate) fn has_foreign_normals(&self) -> bool {
        self.mesh_maps.get(&MeshMapKind::TangentNormal).is_some_and(|map| !map.own && !map.is_even())
    }

    fn mesh_maps_changed(&mut self) {
        self.surface_version = live_preview::new_surface_version();
        self.invalidate_layer_caches();
    }
}
