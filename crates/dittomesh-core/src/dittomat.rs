//! 16-core `parallel_for` procedural `.dittomat` layer-stack evaluator with bounded DAG caching
//! (full-result cache, per-layer prefix snapshots, and per-layer procedural pattern×mask cache).

use crate::det_hash::DetHashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::pool::parallel_for;

pub const DITTOMAT_FLAG_HAS_EMISSIVE: u32 = 1 << 0;
pub const DITTOMAT_FLAG_HAS_NORMAL: u32 = 1 << 1;
pub const DITTOMAT_FLAG_HAS_OPENPBR: u32 = 1 << 2;

pub const DITTOMAT_ENABLE_BASE_COLOR: u32 = 1 << 0;
pub const DITTOMAT_ENABLE_ROUGHNESS: u32 = 1 << 1;
pub const DITTOMAT_ENABLE_METALLIC: u32 = 1 << 2;
pub const DITTOMAT_ENABLE_HEIGHT: u32 = 1 << 3;
pub const DITTOMAT_ENABLE_EMISSIVE: u32 = 1 << 4;

const MAX_BYTE: f32 = 255.0;
const ALPHA_OPAQUE: u32 = 0xFF00_0000;
const TWO_PI: f32 = std::f32::consts::TAU;
const DEFAULT_BASE: f32 = 0.72;
const DEFAULT_ROUGH: f32 = 0.5;
const HASH_A: f32 = 127.1;
const HASH_B: f32 = 311.7;
const HASH_MULT: f32 = 43758.547;
const MASK_BIAS: f32 = 0.5;
const WEAR_LOW: f32 = 0.45;
const WEAR_HIGH: f32 = 0.78;
const AO_HEIGHT_STRENGTH: f32 = 0.35;
const MIN_AO: f32 = 0.25;
const EMISSIVE_EPSILON: f32 = 0.01;
const WEAR_COARSE_W: f32 = 0.7;
const WEAR_FINE_W: f32 = 0.3;
const STRIPE_WARP_AMP: f32 = 0.6;
const SMOOTH_A: f32 = 3.0;
const SMOOTH_B: f32 = 2.0;
const MASK_CONTRAST_GAIN: f32 = 4.0;
const DIRT_GAIN: f32 = 1.15;
const FBM_OCTAVES: usize = 4;
const VORONOI_OFF_X: f32 = 17.3;
const VORONOI_OFF_Y: f32 = 31.7;
const BRICK_MIN_X: f32 = 0.06;
const BRICK_MAX_X: f32 = 0.94;
const BRICK_MIN_Y: f32 = 0.08;
const BRICK_MAX_Y: f32 = 0.92;
const NORMAL_EPS: f32 = 1e-4;
const NORMAL_STRENGTH: f32 = 3.2;
const LOBE_EPSILON: f32 = 1e-3;
const DEFAULT_COAT_ROUGH: f32 = 0.1;

const DEFAULT_MAX_CACHE_BYTES: usize = 96 * 1024 * 1024;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DittoMatCustomSlot {
    pub channel_index: u32,
    pub value: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DittoMatEvalLayer {
    /// 0=Fill, 1=Paint, 2=Adjustment, 3=Mask, 4=Generator, 5=SmartGroup
    pub kind: u32,
    /// 0=Normal, 1=Multiply, 2=Screen, 3=Overlay, 4=SoftLight, 5=Add, 6=Max, 7=Min
    pub blend_mode: u32,
    /// 0=None, 1=Noise, 2=Fbm, 3=Voronoi, 4=EdgeWear, 5=DirtCavity, 6=Stripes, 7=Bricks, 8=Checker
    pub generator: u32,
    /// 0=None, 1=Curvature, 2=AmbientOcclusion, 3=Noise, 4=Gradient
    pub mask_kind: u32,
    /// Bitmask of `DITTOMAT_ENABLE_*`.
    pub enable_flags: u32,
    pub mask_invert: u32,
    pub opacity: f32,
    pub base_r: f32,
    pub base_g: f32,
    pub base_b: f32,
    pub roughness: f32,
    pub metallic: f32,
    pub height: f32,
    pub emissive: f32,
    pub scale: f32,
    pub mask_balance: f32,
    pub mask_contrast: f32,
    pub custom_offset: u32,
    pub custom_count: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DittoMatEvalStats {
    pub cache_hits: u64,
    pub prefix_layers_reused: u64,
    pub patterns_computed: u64,
    pub patterns_reused: u64,
    pub layers_blended: u64,
    pub packs_computed: u64,
}

#[derive(Clone)]
struct ChannelSnapshot {
    r: Vec<f32>,
    g: Vec<f32>,
    b: Vec<f32>,
    ao: Vec<f32>,
    rough: Vec<f32>,
    metal: Vec<f32>,
    height: Vec<f32>,
    em: Vec<f32>,
    custom: Vec<Vec<f32>>,
}

const PARALLEL_PLANE_THRESHOLD: usize = 16_384;
const PARALLEL_COPY_U32_THRESHOLD: usize = 65_536;

fn alloc_uninit_f32(count: usize) -> Vec<f32> {
    let mut v = Vec::with_capacity(count);
    // SAFETY: `f32` is `Copy`; callers fill every slot `0..count` before reading.
    unsafe { v.set_len(count) };
    v
}

fn copy_u32_slice_parallel(dst: &mut [u32], src: &[u32]) {
    let len = dst.len().min(src.len());
    if len < PARALLEL_COPY_U32_THRESHOLD {
        dst[..len].copy_from_slice(&src[..len]);
        return;
    }
    let dst_ptr = dst.as_mut_ptr() as usize;
    let src_ptr = src.as_ptr() as usize;
    parallel_for(len, 16_384, |s, e| unsafe {
        std::ptr::copy_nonoverlapping((src_ptr as *const u32).add(s), (dst_ptr as *mut u32).add(s), e - s);
    });
}

fn clone_u32_vec_parallel(src: &[u32]) -> Vec<u32> {
    let len = src.len();
    if len < PARALLEL_COPY_U32_THRESHOLD {
        return src.to_vec();
    }
    let mut out = Vec::with_capacity(len);
    // SAFETY: `u32` is `Copy`; `copy_u32_slice_parallel` writes every slot `0..len`.
    unsafe { out.set_len(len) };
    copy_u32_slice_parallel(&mut out, src);
    out
}

struct InitChannelValues {
    r: f32,
    g: f32,
    b: f32,
    ao: f32,
    rough: f32,
    metal: f32,
    height: f32,
    em: f32,
    custom: Vec<f32>,
}

impl InitChannelValues {
    fn defaults(custom_defaults: &[f32]) -> Self {
        Self {
            r: DEFAULT_BASE,
            g: DEFAULT_BASE,
            b: DEFAULT_BASE,
            ao: 1.0,
            rough: DEFAULT_ROUGH,
            metal: 0.0,
            height: 0.0,
            em: 0.0,
            custom: custom_defaults.iter().map(|&d| d.clamp(0.0, 1.0)).collect(),
        }
    }

    fn from_layer0_if_opaque_uniform(
        layer: &DittoMatEvalLayer,
        custom_defaults: &[f32],
        custom_slots: &[DittoMatCustomSlot],
    ) -> Option<Self> {
        let opacity = layer.opacity.clamp(0.0, 1.0);
        if opacity < 1.0 || layer.blend_mode != 0 || layer_needs_pattern_buffer(layer) {
            return None;
        }
        let mut vals = Self::defaults(custom_defaults);
        if (layer.enable_flags & DITTOMAT_ENABLE_BASE_COLOR) != 0 {
            vals.r = layer.base_r.clamp(0.0, 2.0);
            vals.g = layer.base_g.clamp(0.0, 2.0);
            vals.b = layer.base_b.clamp(0.0, 2.0);
        }
        if (layer.enable_flags & DITTOMAT_ENABLE_ROUGHNESS) != 0 {
            vals.rough = layer.roughness.clamp(0.0, 2.0);
        }
        if (layer.enable_flags & DITTOMAT_ENABLE_METALLIC) != 0 {
            vals.metal = layer.metallic.clamp(0.0, 2.0);
        }
        if (layer.enable_flags & DITTOMAT_ENABLE_EMISSIVE) != 0 {
            vals.em = layer.emissive.clamp(0.0, 2.0);
        }
        if (layer.enable_flags & DITTOMAT_ENABLE_HEIGHT) != 0 {
            vals.height = layer.height.clamp(0.0, 2.0);
            let ao_sub = layer.height.abs() * opacity * AO_HEIGHT_STRENGTH;
            if ao_sub > 0.0 {
                vals.ao = (1.0 - ao_sub).clamp(MIN_AO, 1.0);
            }
        }
        let c_start = (layer.custom_offset as usize).min(custom_slots.len());
        let c_end = c_start.saturating_add(layer.custom_count as usize).min(custom_slots.len());
        for slot in &custom_slots[c_start..c_end] {
            let ci = slot.channel_index as usize;
            if ci < vals.custom.len() {
                vals.custom[ci] = slot.value.clamp(0.0, 2.0);
            }
        }
        Some(vals)
    }
}

impl ChannelSnapshot {
    fn new_with_values(count: usize, vals: &InitChannelValues) -> Self {
        if count < PARALLEL_PLANE_THRESHOLD {
            return Self {
                r: vec![vals.r; count],
                g: vec![vals.g; count],
                b: vec![vals.b; count],
                ao: vec![vals.ao; count],
                rough: vec![vals.rough; count],
                metal: vec![vals.metal; count],
                height: vec![vals.height; count],
                em: vec![vals.em; count],
                custom: vals.custom.iter().map(|&v| vec![v; count]).collect(),
            };
        }
        let mut snap = Self {
            r: alloc_uninit_f32(count),
            g: alloc_uninit_f32(count),
            b: alloc_uninit_f32(count),
            ao: alloc_uninit_f32(count),
            rough: alloc_uninit_f32(count),
            metal: alloc_uninit_f32(count),
            height: alloc_uninit_f32(count),
            em: alloc_uninit_f32(count),
            custom: vals.custom.iter().map(|_| alloc_uninit_f32(count)).collect(),
        };
        snap.fill_all_parallel(count, vals);
        snap
    }

    fn reset_with_values(&mut self, count: usize, vals: &InitChannelValues) {
        fn resize_plane(v: &mut Vec<f32>, count: usize) {
            if v.capacity() < count {
                v.reserve(count - v.len());
            }
            // SAFETY: `f32` is `Copy`; caller overwrites every slot `0..count` immediately below.
            unsafe { v.set_len(count) };
        }
        resize_plane(&mut self.r, count);
        resize_plane(&mut self.g, count);
        resize_plane(&mut self.b, count);
        resize_plane(&mut self.ao, count);
        resize_plane(&mut self.rough, count);
        resize_plane(&mut self.metal, count);
        resize_plane(&mut self.height, count);
        resize_plane(&mut self.em, count);
        for plane in &mut self.custom {
            resize_plane(plane, count);
        }
        if count < PARALLEL_PLANE_THRESHOLD {
            self.r.fill(vals.r);
            self.g.fill(vals.g);
            self.b.fill(vals.b);
            self.ao.fill(vals.ao);
            self.rough.fill(vals.rough);
            self.metal.fill(vals.metal);
            self.height.fill(vals.height);
            self.em.fill(vals.em);
            for (plane, &v) in self.custom.iter_mut().zip(&vals.custom) {
                plane.fill(v);
            }
        } else {
            self.fill_all_parallel(count, vals);
        }
    }

    fn fill_all_parallel(&mut self, count: usize, vals: &InitChannelValues) {
        let r_ptr = self.r.as_mut_ptr() as usize;
        let g_ptr = self.g.as_mut_ptr() as usize;
        let b_ptr = self.b.as_mut_ptr() as usize;
        let ao_ptr = self.ao.as_mut_ptr() as usize;
        let rough_ptr = self.rough.as_mut_ptr() as usize;
        let metal_ptr = self.metal.as_mut_ptr() as usize;
        let height_ptr = self.height.as_mut_ptr() as usize;
        let em_ptr = self.em.as_mut_ptr() as usize;
        let custom_ptrs: Vec<(usize, f32)> = self
            .custom
            .iter_mut()
            .zip(&vals.custom)
            .map(|(plane, &v)| (plane.as_mut_ptr() as usize, v))
            .collect();
        let (vr, vg, vb, vao, vrough, vmetal, vheight, vem) = (
            vals.r, vals.g, vals.b, vals.ao, vals.rough, vals.metal, vals.height, vals.em,
        );
        parallel_for(count, 4096, |s, e| {
            let len = e - s;
            unsafe {
                std::slice::from_raw_parts_mut((r_ptr as *mut f32).add(s), len).fill(vr);
                std::slice::from_raw_parts_mut((g_ptr as *mut f32).add(s), len).fill(vg);
                std::slice::from_raw_parts_mut((b_ptr as *mut f32).add(s), len).fill(vb);
                std::slice::from_raw_parts_mut((ao_ptr as *mut f32).add(s), len).fill(vao);
                std::slice::from_raw_parts_mut((rough_ptr as *mut f32).add(s), len).fill(vrough);
                std::slice::from_raw_parts_mut((metal_ptr as *mut f32).add(s), len).fill(vmetal);
                std::slice::from_raw_parts_mut((height_ptr as *mut f32).add(s), len).fill(vheight);
                std::slice::from_raw_parts_mut((em_ptr as *mut f32).add(s), len).fill(vem);
                for &(cp, v) in &custom_ptrs {
                    std::slice::from_raw_parts_mut((cp as *mut f32).add(s), len).fill(v);
                }
            }
        });
    }

    fn clone_parallel(&self) -> Self {
        let count = self.r.len();
        if count < PARALLEL_PLANE_THRESHOLD {
            return self.clone();
        }
        let mut out = Self {
            r: alloc_uninit_f32(count),
            g: alloc_uninit_f32(count),
            b: alloc_uninit_f32(count),
            ao: alloc_uninit_f32(count),
            rough: alloc_uninit_f32(count),
            metal: alloc_uninit_f32(count),
            height: alloc_uninit_f32(count),
            em: alloc_uninit_f32(count),
            custom: self.custom.iter().map(|_| alloc_uninit_f32(count)).collect(),
        };
        let pairs: Vec<(usize, usize)> = [
            (out.r.as_mut_ptr() as usize, self.r.as_ptr() as usize),
            (out.g.as_mut_ptr() as usize, self.g.as_ptr() as usize),
            (out.b.as_mut_ptr() as usize, self.b.as_ptr() as usize),
            (out.ao.as_mut_ptr() as usize, self.ao.as_ptr() as usize),
            (out.rough.as_mut_ptr() as usize, self.rough.as_ptr() as usize),
            (out.metal.as_mut_ptr() as usize, self.metal.as_ptr() as usize),
            (out.height.as_mut_ptr() as usize, self.height.as_ptr() as usize),
            (out.em.as_mut_ptr() as usize, self.em.as_ptr() as usize),
        ]
        .into_iter()
        .chain(
            out.custom
                .iter_mut()
                .zip(&self.custom)
                .map(|(d, s)| (d.as_mut_ptr() as usize, s.as_ptr() as usize)),
        )
        .collect();
        parallel_for(count, 4096, |s, e| {
            let len = e - s;
            unsafe {
                for &(dp, sp) in &pairs {
                    std::ptr::copy_nonoverlapping((sp as *const f32).add(s), (dp as *mut f32).add(s), len);
                }
            }
        });
        out
    }

    fn approx_bytes(&self) -> usize {
        (8 + self.custom.len()) * self.r.len() * std::mem::size_of::<f32>()
    }
}

struct CachedPattern {
    data: Arc<Vec<f32>>,
    last_used: u64,
}

struct CachedPrefix {
    snapshot: ChannelSnapshot,
    last_used: u64,
}

struct CachedPackedResult {
    base: Vec<u32>,
    aorm: Vec<u32>,
    emissive: Vec<u32>,
    normal: Vec<u32>,
    openpbr: Vec<u32>,
    flags: u32,
    last_used: u64,
}

impl CachedPackedResult {
    fn approx_bytes(&self) -> usize {
        (self.base.len() + self.aorm.len() + self.emissive.len() + self.normal.len() + self.openpbr.len())
            * std::mem::size_of::<u32>()
    }
}

pub struct DittoMatEvaluatorEngine {
    patterns: DetHashMap<u64, CachedPattern>,
    prefixes: DetHashMap<u64, CachedPrefix>,
    results: DetHashMap<u64, CachedPackedResult>,
    cache_bytes: usize,
    max_cache_bytes: usize,
    tick: u64,
    stats: DittoMatEvalStats,
}

impl Default for DittoMatEvaluatorEngine {
    fn default() -> Self {
        Self::with_budget_bytes(DEFAULT_MAX_CACHE_BYTES)
    }
}

impl DittoMatEvaluatorEngine {
    pub fn with_budget_bytes(max_cache_bytes: usize) -> Self {
        Self {
            patterns: DetHashMap::default(),
            prefixes: DetHashMap::default(),
            results: DetHashMap::default(),
            cache_bytes: 0,
            max_cache_bytes: max_cache_bytes.max(1024 * 1024),
            tick: 0,
            stats: DittoMatEvalStats::default(),
        }
    }

    pub fn clear_cache(&mut self) {
        self.patterns.clear();
        self.prefixes.clear();
        self.results.clear();
        self.cache_bytes = 0;
    }

    pub fn stats(&self) -> DittoMatEvalStats {
        self.stats
    }

    pub fn reset_stats(&mut self) {
        self.stats = DittoMatEvalStats::default();
    }

    pub fn cache_bytes(&self) -> usize {
        self.cache_bytes
    }

    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1).max(1);
        self.tick
    }

    fn evict_if_needed(&mut self, incoming_bytes: usize) {
        while self.cache_bytes.saturating_add(incoming_bytes) > self.max_cache_bytes {
            // Find the single oldest entry across all three bounded maps.
            let oldest_pat = self.patterns.iter().min_by_key(|(_, v)| v.last_used).map(|(&k, v)| (k, v.last_used));
            let oldest_pre = self.prefixes.iter().min_by_key(|(_, v)| v.last_used).map(|(&k, v)| (k, v.last_used));
            let oldest_res = self.results.iter().min_by_key(|(_, v)| v.last_used).map(|(&k, v)| (k, v.last_used));

            let mut best_kind = 0u8;
            let mut best_key = 0u64;
            let mut best_tick = u64::MAX;
            if let Some((k, t)) = oldest_pat {
                if t < best_tick {
                    best_kind = 1;
                    best_key = k;
                    best_tick = t;
                }
            }
            if let Some((k, t)) = oldest_pre {
                if t < best_tick {
                    best_kind = 2;
                    best_key = k;
                    best_tick = t;
                }
            }
            if let Some((k, t)) = oldest_res {
                if t < best_tick {
                    best_kind = 3;
                    best_key = k;
                }
            }
            match best_kind {
                1 => {
                    if let Some(old) = self.patterns.remove(&best_key) {
                        self.cache_bytes = self.cache_bytes.saturating_sub(old.data.len() * std::mem::size_of::<f32>());
                    }
                }
                2 => {
                    if let Some(old) = self.prefixes.remove(&best_key) {
                        self.cache_bytes = self.cache_bytes.saturating_sub(old.snapshot.approx_bytes());
                    }
                }
                3 => {
                    if let Some(old) = self.results.remove(&best_key) {
                        self.cache_bytes = self.cache_bytes.saturating_sub(old.approx_bytes());
                    }
                }
                _ => break,
            }
        }
    }

    /// Evaluates the flattened visible `.dittomat` layer stack into ARGB32 output slices across
    /// all available CPU cores, reusing full-result, prefix-DAG, and pattern×mask caches.
    ///
    /// `role_indices`: `[opacity_idx, coat_idx, coat_rough_idx, fuzz_idx, sss_idx]` (`-1` if absent).
    /// `solo_custom_idx`: `-1` for full PBR output, or `0..custom_defaults.len()` for grayscale custom solo.
    /// Returns `DITTOMAT_FLAG_*` bitmask describing which optional output buffers are populated.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate(
        &mut self,
        size: u32,
        layers: &[DittoMatEvalLayer],
        custom_defaults: &[f32],
        custom_slots: &[DittoMatCustomSlot],
        role_indices: [i32; 5],
        solo_custom_idx: i32,
        out_base: &mut [u32],
        out_aorm: &mut [u32],
        out_emissive: &mut [u32],
        out_normal: &mut [u32],
        out_openpbr: &mut [u32],
    ) -> Result<u32, String> {
        let sz = size as usize;
        let count = sz.checked_mul(sz).ok_or_else(|| "dittomat size overflow".to_string())?;
        if sz == 0 || out_base.len() < count {
            return Err(format!("Invalid output size for {size}x{size}"));
        }

        // Compute prefix hashes (base defaults + each cumulative layer) and full result key.
        let mut prefix_hashes = Vec::with_capacity(layers.len() + 1);
        let mut h = hash_base_state(size, custom_defaults);
        prefix_hashes.push(h);
        for layer in layers {
            h = hash_layer_step(h, layer, custom_slots);
            prefix_hashes.push(h);
        }
        let result_key = hash_result_key(h, role_indices, solo_custom_idx);
        let _background = (size > crate::pool::BACKGROUND_EDGE).then(crate::pool::background);

        // 1. O(1) Full-result cache hit.
        let now = self.next_tick();
        if let Some(hit) = self.results.get_mut(&result_key) {
            hit.last_used = now;
            self.stats.cache_hits += 1;
            copy_u32_slice_parallel(&mut out_base[..count], &hit.base[..count]);
            if solo_custom_idx < 0 {
                if out_aorm.len() >= count && hit.aorm.len() >= count {
                    copy_u32_slice_parallel(&mut out_aorm[..count], &hit.aorm[..count]);
                }
                if (hit.flags & DITTOMAT_FLAG_HAS_EMISSIVE) != 0 && out_emissive.len() >= count && hit.emissive.len() >= count {
                    copy_u32_slice_parallel(&mut out_emissive[..count], &hit.emissive[..count]);
                }
                if (hit.flags & DITTOMAT_FLAG_HAS_NORMAL) != 0 && out_normal.len() >= count && hit.normal.len() >= count {
                    copy_u32_slice_parallel(&mut out_normal[..count], &hit.normal[..count]);
                }
                if (hit.flags & DITTOMAT_FLAG_HAS_OPENPBR) != 0 && out_openpbr.len() >= count && hit.openpbr.len() >= count {
                    copy_u32_slice_parallel(&mut out_openpbr[..count], &hit.openpbr[..count]);
                }
            }
            return Ok(hit.flags);
        }

        let any_em_layer = layers
            .iter()
            .any(|l| l.opacity > 0.0 && (l.enable_flags & DITTOMAT_ENABLE_EMISSIVE) != 0 && l.emissive > 0.0);
        let any_height_layer = layers
            .iter()
            .any(|l| l.opacity > 0.0 && (l.enable_flags & DITTOMAT_ENABLE_HEIGHT) != 0 && l.height != 0.0);
        let texel_bytes = (8 + custom_defaults.len()) * std::mem::size_of::<f32>();
        if solo_custom_idx < 0 && sz > BAND_ROWS && count.saturating_mul(texel_bytes) > self.max_cache_bytes / 2 {
            // Nothing in between fits in the cache, so nothing in between has to exist for the whole texture at once.
            if [out_aorm.len(), out_emissive.len(), out_normal.len(), out_openpbr.len()].iter().any(|&len| len < count) {
                return Err(format!("Output channel buffer too small for {size}x{size}"));
            }
            let flags = evaluate_in_bands(
                sz,
                layers,
                custom_defaults,
                custom_slots,
                role_indices,
                any_em_layer,
                any_height_layer,
                out_base,
                out_aorm,
                out_emissive,
                out_normal,
                out_openpbr,
            );
            self.stats.layers_blended += layers.len() as u64;
            self.stats.patterns_computed += layers.iter().filter(|l| l.opacity > 0.0 && layer_needs_pattern_buffer(l)).count() as u64;
            self.stats.packs_computed += 1;
            self.keep_result(result_key, count, flags, false, out_base, out_aorm, out_emissive, out_normal, out_openpbr);
            return Ok(flags);
        }

        // 2. Find deepest cached prefix snapshot 0..=layers.len() to skip unchanged lower layers!
        let mut start_layer = 0usize;
        let mut channels = None;
        for idx in (1..=layers.len()).rev() {
            let pkey = prefix_hashes[idx];
            if let Some(pre) = self.prefixes.get_mut(&pkey) {
                pre.last_used = now;
                channels = Some(pre.snapshot.clone_parallel());
                start_layer = idx;
                self.stats.prefix_layers_reused += idx as u64;
                break;
            }
        }
        let mut ch = if let Some(cached) = channels {
            cached
        } else if let Some(folded) = layers
            .first()
            .and_then(|l0| InitChannelValues::from_layer0_if_opaque_uniform(l0, custom_defaults, custom_slots))
        {
            let snap = ChannelSnapshot::new_with_values(count, &folded);
            self.stats.layers_blended += 1;
            let snap_bytes = snap.approx_bytes();
            if 1 < layers.len() && snap_bytes <= self.max_cache_bytes / 2 {
                let pkey = prefix_hashes[1];
                if !self.prefixes.contains_key(&pkey) {
                    let ptick = self.next_tick();
                    self.evict_if_needed(snap_bytes);
                    self.cache_bytes += snap_bytes;
                    self.prefixes.insert(
                        pkey,
                        CachedPrefix {
                            snapshot: snap.clone_parallel(),
                            last_used: ptick,
                        },
                    );
                }
            }
            start_layer = 1;
            snap
        } else {
            ChannelSnapshot::new_with_values(count, &InitChannelValues::defaults(custom_defaults))
        };

        // 3. Evaluate remaining layers start_layer..layers.len() using cached/parallel pattern×mask.
        for li in start_layer..layers.len() {
            let layer = &layers[li];
            let opacity = layer.opacity.clamp(0.0, 1.0);
            if opacity > 0.0 {
                let needs_pattern = layer_needs_pattern_buffer(layer);
                if needs_pattern {
                    let pat_key = hash_pattern_key(size, layer);
                    let pat_tick = self.next_tick();
                    let pat_data: Arc<Vec<f32>> = if let Some(entry) = self.patterns.get_mut(&pat_key) {
                        entry.last_used = pat_tick;
                        self.stats.patterns_reused += 1;
                        Arc::clone(&entry.data)
                    } else {
                        let computed = Arc::new(compute_layer_pattern_parallel(sz, 0..sz, layer));
                        self.stats.patterns_computed += 1;
                        let bytes = computed.len() * std::mem::size_of::<f32>();
                        if bytes <= self.max_cache_bytes / 2 {
                            self.evict_if_needed(bytes);
                            self.cache_bytes += bytes;
                            self.patterns.insert(
                                pat_key,
                                CachedPattern {
                                    data: Arc::clone(&computed),
                                    last_used: pat_tick,
                                },
                            );
                        }
                        computed
                    };
                    blend_layer_with_pattern_parallel(&mut ch, layer, custom_slots, &pat_data, opacity);
                } else {
                    blend_layer_uniform_parallel(&mut ch, layer, custom_slots, opacity);
                }
            }
            self.stats.layers_blended += 1;

            // Cache cumulative prefix snapshot after every layer (bounded by max_cache_bytes)
            // so editing any upper layer reuses all lower layers in O(1) memcpy.
            let snap_bytes = ch.approx_bytes();
            if li + 1 < layers.len() && snap_bytes <= self.max_cache_bytes / 2 {
                let pkey = prefix_hashes[li + 1];
                if !self.prefixes.contains_key(&pkey) {
                    let ptick = self.next_tick();
                    self.evict_if_needed(snap_bytes);
                    self.cache_bytes += snap_bytes;
                    self.prefixes.insert(
                        pkey,
                        CachedPrefix {
                            snapshot: ch.clone_parallel(),
                            last_used: ptick,
                        },
                    );
                }
            }
        }

        // 4. Pack final output textures across 16 cores.
        self.stats.packs_computed += 1;
        let flags: u32;
        if solo_custom_idx >= 0 && (solo_custom_idx as usize) < ch.custom.len() {
            let solo_slice = &ch.custom[solo_custom_idx as usize];
            let base_ptr = out_base.as_mut_ptr() as usize;
            parallel_for(count, 4096, |s, e| {
                let dst = base_ptr as *mut u32;
                for i in s..e {
                    let v = solo_slice[i];
                    unsafe {
                        *dst.add(i) = pack_rgb(v, v, v);
                    }
                }
            });
            flags = 0;
        } else {
            if out_aorm.len() < count
                || out_emissive.len() < count
                || out_normal.len() < count
                || out_openpbr.len() < count
            {
                return Err(format!("Output channel buffer too small for {size}x{size}"));
            }
            let packed = pack_pbr_textures_parallel(
                &ch,
                sz,
                0,
                role_indices,
                any_em_layer,
                any_height_layer,
                out_base,
                out_aorm,
                out_emissive,
                out_normal,
                out_openpbr,
            );
            flags = packed.flags();
        }

        // 5. Store final packed result in bounded cache for instant unchanged hits.
        self.keep_result(
            result_key, count, flags, solo_custom_idx >= 0, out_base, out_aorm, out_emissive, out_normal, out_openpbr,
        );
        Ok(flags)
    }

    /// Caches a result, unless it is too large for that. A solo result has only its base.
    #[allow(clippy::too_many_arguments)]
    fn keep_result(
        &mut self,
        key: u64,
        count: usize,
        flags: u32,
        is_solo: bool,
        out_base: &[u32],
        out_aorm: &[u32],
        out_emissive: &[u32],
        out_normal: &[u32],
        out_openpbr: &[u32],
    ) {
        let optional = [DITTOMAT_FLAG_HAS_EMISSIVE, DITTOMAT_FLAG_HAS_NORMAL, DITTOMAT_FLAG_HAS_OPENPBR];
        let planes = if is_solo { 1 } else { 2 + optional.iter().filter(|&&flag| flags & flag != 0).count() };
        let res_bytes = count * planes * std::mem::size_of::<u32>();
        if res_bytes > self.max_cache_bytes / 2 {
            return;
        }
        let mut cached = CachedPackedResult {
            base: clone_u32_vec_parallel(&out_base[..count]),
            aorm: if !is_solo { clone_u32_vec_parallel(&out_aorm[..count]) } else { Vec::new() },
            emissive: if !is_solo && (flags & DITTOMAT_FLAG_HAS_EMISSIVE) != 0 {
                clone_u32_vec_parallel(&out_emissive[..count])
            } else {
                Vec::new()
            },
            normal: if !is_solo && (flags & DITTOMAT_FLAG_HAS_NORMAL) != 0 {
                clone_u32_vec_parallel(&out_normal[..count])
            } else {
                Vec::new()
            },
            openpbr: if !is_solo && (flags & DITTOMAT_FLAG_HAS_OPENPBR) != 0 {
                clone_u32_vec_parallel(&out_openpbr[..count])
            } else {
                Vec::new()
            },
            flags,
            last_used: self.next_tick(),
        };
        self.evict_if_needed(res_bytes);
        cached.last_used = self.next_tick();
        self.cache_bytes += res_bytes;
        self.results.insert(key, cached);
    }
}

/// Rows evaluated at once where the whole texture would take too much memory.
const BAND_ROWS: usize = 128;

/// The same as evaluating everything at once, but the channels only exist for a few rows at a time. Each band has one more
/// row above and below, for the slopes at its edges.
#[allow(clippy::too_many_arguments)]
fn evaluate_in_bands(
    size: usize,
    layers: &[DittoMatEvalLayer],
    custom_defaults: &[f32],
    custom_slots: &[DittoMatCustomSlot],
    role_indices: [i32; 5],
    any_em_layer: bool,
    any_height_layer: bool,
    out_base: &mut [u32],
    out_aorm: &mut [u32],
    out_emissive: &mut [u32],
    out_normal: &mut [u32],
    out_openpbr: &mut [u32],
) -> u32 {
    let mut all: Option<PackedRows> = None;
    let (init_vals, remaining_layers) = match layers
        .first()
        .and_then(|l0| InitChannelValues::from_layer0_if_opaque_uniform(l0, custom_defaults, custom_slots))
    {
        Some(vals) => (vals, &layers[1..]),
        None => (InitChannelValues::defaults(custom_defaults), layers),
    };
    let max_band = (BAND_ROWS.min(size) + 2) * size;
    let mut ch = ChannelSnapshot::new_with_values(max_band, &init_vals);
    let mut pattern: Vec<f32> = Vec::new();
    for first in (0..size).step_by(BAND_ROWS) {
        let rows = BAND_ROWS.min(size - first);
        let band_count = (rows + 2) * size;
        if first > 0 || band_count != max_band {
            ch.reset_with_values(band_count, &init_vals);
        }
        for layer in remaining_layers {
            let opacity = layer.opacity.clamp(0.0, 1.0);
            if opacity <= 0.0 {
                continue;
            }
            if layer_needs_pattern_buffer(layer) {
                compute_layer_pattern_into(size, first + size - 1..first + size + rows + 1, layer, &mut pattern);
                blend_layer_with_pattern_parallel(&mut ch, layer, custom_slots, &pattern, opacity);
            } else {
                blend_layer_uniform_parallel(&mut ch, layer, custom_slots, opacity);
            }
        }
        let texels = first * size..(first + rows) * size;
        let packed = pack_pbr_textures_parallel(
            &ch,
            size,
            1,
            role_indices,
            any_em_layer,
            any_height_layer,
            &mut out_base[texels.clone()],
            &mut out_aorm[texels.clone()],
            &mut out_emissive[texels.clone()],
            &mut out_normal[texels.clone()],
            &mut out_openpbr[texels],
        );
        all = Some(all.map_or(packed, |before| before.with(packed)));
    }
    all.map_or(0, |packed| packed.flags())
}

/// What is known about rows after packing them.
#[derive(Clone, Copy)]
struct PackedRows {
    has_emissive: bool,
    has_openpbr: bool,
    lowest: f32,
    highest: f32,
}

impl PackedRows {
    fn with(self, more: Self) -> Self {
        Self {
            has_emissive: self.has_emissive || more.has_emissive,
            has_openpbr: self.has_openpbr || more.has_openpbr,
            lowest: self.lowest.min(more.lowest),
            highest: self.highest.max(more.highest),
        }
    }

    fn has_normal(self) -> bool {
        self.highest - self.lowest >= NORMAL_EPS
    }

    fn flags(self) -> u32 {
        [
            (self.has_emissive, DITTOMAT_FLAG_HAS_EMISSIVE),
            (self.has_normal(), DITTOMAT_FLAG_HAS_NORMAL),
            (self.has_openpbr, DITTOMAT_FLAG_HAS_OPENPBR),
        ]
        .iter()
        .filter(|(has, _)| *has)
        .fold(0, |flags, (_, flag)| flags | flag)
    }
}

#[inline]
fn layer_needs_pattern_buffer(layer: &DittoMatEvalLayer) -> bool {
    let is_fill_like = matches!(layer.kind, 0 | 1 | 2);
    let has_gen = !is_fill_like && layer.generator != 0;
    let has_mask = layer.mask_kind != 0;
    has_gen || has_mask
}

/// The pattern of `rows`, which start again at the top after the last one.
fn compute_layer_pattern_parallel(size: usize, rows: std::ops::Range<usize>, layer: &DittoMatEvalLayer) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows.len() * size);
    compute_layer_pattern_into(size, rows, layer, &mut out);
    out
}

fn compute_layer_pattern_into(size: usize, rows: std::ops::Range<usize>, layer: &DittoMatEvalLayer, out: &mut Vec<f32>) {
    let count = rows.len() * size;
    out.clear();
    out.reserve(count);
    // SAFETY: `f32` is Copy and every index `0..count` is written below.
    unsafe { out.set_len(count) };
    let inv = 1.0f32 / (size as f32);
    let out_ptr = out.as_mut_ptr() as usize;
    let eval = LayerPatternLut::new(*layer);
    let eval_ref = &eval;
    parallel_for(rows.len(), 16, |y_start, y_end| {
        let dst = out_ptr as *mut f32;
        for y in y_start..y_end {
            let v = (((rows.start + y) % size) as f32 + MASK_BIAS) * inv;
            let row = y * size;
            let row_eval = eval_ref.prepare_row(v);
            for x in 0..size {
                let u = (x as f32 + MASK_BIAS) * inv;
                unsafe {
                    *dst.add(row + x) = row_eval.sample_x(u);
                }
            }
        }
    });
}

fn blend_layer_with_pattern_parallel(
    ch: &mut ChannelSnapshot,
    layer: &DittoMatEvalLayer,
    custom_slots: &[DittoMatCustomSlot],
    pattern: &[f32],
    opacity: f32,
) {
    let count = ch.r.len();
    let l = *layer;
    let c_start = (l.custom_offset as usize).min(custom_slots.len());
    let c_end = c_start.saturating_add(l.custom_count as usize).min(custom_slots.len());
    let c_slice = &custom_slots[c_start..c_end];

    let r_ptr = ch.r.as_mut_ptr() as usize;
    let g_ptr = ch.g.as_mut_ptr() as usize;
    let b_ptr = ch.b.as_mut_ptr() as usize;
    let ao_ptr = ch.ao.as_mut_ptr() as usize;
    let rough_ptr = ch.rough.as_mut_ptr() as usize;
    let metal_ptr = ch.metal.as_mut_ptr() as usize;
    let height_ptr = ch.height.as_mut_ptr() as usize;
    let em_ptr = ch.em.as_mut_ptr() as usize;
    let custom_ptrs: Vec<usize> = ch.custom.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();

    let en_base = (l.enable_flags & DITTOMAT_ENABLE_BASE_COLOR) != 0;
    let en_rough = (l.enable_flags & DITTOMAT_ENABLE_ROUGHNESS) != 0;
    let en_metal = (l.enable_flags & DITTOMAT_ENABLE_METALLIC) != 0;
    let en_height = (l.enable_flags & DITTOMAT_ENABLE_HEIGHT) != 0;
    let en_em = (l.enable_flags & DITTOMAT_ENABLE_EMISSIVE) != 0;
    let mode = l.blend_mode;
    let ao_sub = l.height.abs() * AO_HEIGHT_STRENGTH;

    parallel_for(count, 4096, |s, e| {
        let r_p = r_ptr as *mut f32;
        let g_p = g_ptr as *mut f32;
        let b_p = b_ptr as *mut f32;
        let ao_p = ao_ptr as *mut f32;
        let rough_p = rough_ptr as *mut f32;
        let metal_p = metal_ptr as *mut f32;
        let height_p = height_ptr as *mut f32;
        let em_p = em_ptr as *mut f32;
        macro_rules! run_pattern_mode {
            ($mode_const:expr) => {{
                for i in s..e {
                    let mask = (pattern[i] * opacity).clamp(0.0, 1.0);
                    if mask <= 0.0 {
                        continue;
                    }
                    unsafe {
                        if en_base {
                            *r_p.add(i) = blend_scalar_mode::<$mode_const>(*r_p.add(i), l.base_r, mask);
                            *g_p.add(i) = blend_scalar_mode::<$mode_const>(*g_p.add(i), l.base_g, mask);
                            *b_p.add(i) = blend_scalar_mode::<$mode_const>(*b_p.add(i), l.base_b, mask);
                        }
                        if en_rough {
                            *rough_p.add(i) = blend_scalar_mode::<$mode_const>(*rough_p.add(i), l.roughness, mask);
                        }
                        if en_metal {
                            *metal_p.add(i) = blend_scalar_mode::<$mode_const>(*metal_p.add(i), l.metallic, mask);
                        }
                        if en_em {
                            *em_p.add(i) = blend_scalar_mode::<$mode_const>(*em_p.add(i), l.emissive, mask);
                        }
                        if en_height {
                            *height_p.add(i) = blend_scalar_mode::<$mode_const>(*height_p.add(i), l.height, mask);
                            *ao_p.add(i) = (*ao_p.add(i) - ao_sub * mask).clamp(MIN_AO, 1.0);
                        }
                        for slot in c_slice {
                            let ci = slot.channel_index as usize;
                            if ci < custom_ptrs.len() {
                                let cp = custom_ptrs[ci] as *mut f32;
                                *cp.add(i) = blend_scalar_mode::<$mode_const>(*cp.add(i), slot.value, mask);
                            }
                        }
                    }
                }
            }};
        }
        match mode {
            0 => run_pattern_mode!(0),
            1 => run_pattern_mode!(1),
            2 => run_pattern_mode!(2),
            3 => run_pattern_mode!(3),
            4 => run_pattern_mode!(4),
            5 => run_pattern_mode!(5),
            6 => run_pattern_mode!(6),
            7 => run_pattern_mode!(7),
            _ => run_pattern_mode!(0),
        }
    });
}

fn blend_layer_uniform_parallel(
    ch: &mut ChannelSnapshot,
    layer: &DittoMatEvalLayer,
    custom_slots: &[DittoMatCustomSlot],
    mask: f32,
) {
    let count = ch.r.len();
    let l = *layer;
    let c_start = (l.custom_offset as usize).min(custom_slots.len());
    let c_end = c_start.saturating_add(l.custom_count as usize).min(custom_slots.len());
    let c_slice = &custom_slots[c_start..c_end];

    let en_base = (l.enable_flags & DITTOMAT_ENABLE_BASE_COLOR) != 0;
    let en_rough = (l.enable_flags & DITTOMAT_ENABLE_ROUGHNESS) != 0;
    let en_metal = (l.enable_flags & DITTOMAT_ENABLE_METALLIC) != 0;
    let en_height = (l.enable_flags & DITTOMAT_ENABLE_HEIGHT) != 0;
    let en_em = (l.enable_flags & DITTOMAT_ENABLE_EMISSIVE) != 0;
    let mode = l.blend_mode;
    let ao_sub = l.height.abs() * mask * AO_HEIGHT_STRENGTH;
    if mode == 0 && mask >= 1.0 {
        let br = l.base_r.clamp(0.0, 2.0);
        let bg = l.base_g.clamp(0.0, 2.0);
        let bb = l.base_b.clamp(0.0, 2.0);
        let rough_v = l.roughness.clamp(0.0, 2.0);
        let metal_v = l.metallic.clamp(0.0, 2.0);
        let em_v = l.emissive.clamp(0.0, 2.0);
        let height_v = l.height.clamp(0.0, 2.0);
        let r_ptr = ch.r.as_mut_ptr() as usize;
        let g_ptr = ch.g.as_mut_ptr() as usize;
        let b_ptr = ch.b.as_mut_ptr() as usize;
        let ao_ptr = ch.ao.as_mut_ptr() as usize;
        let rough_ptr = ch.rough.as_mut_ptr() as usize;
        let metal_ptr = ch.metal.as_mut_ptr() as usize;
        let height_ptr = ch.height.as_mut_ptr() as usize;
        let em_ptr = ch.em.as_mut_ptr() as usize;
        let custom_ptrs: Vec<(usize, f32)> = c_slice
            .iter()
            .filter_map(|slot| {
                let ci = slot.channel_index as usize;
                (ci < ch.custom.len()).then(|| (ch.custom[ci].as_mut_ptr() as usize, slot.value.clamp(0.0, 2.0)))
            })
            .collect();
        parallel_for(count, 4096, |s, e| {
            let len = e - s;
            unsafe {
                if en_base {
                    std::slice::from_raw_parts_mut((r_ptr as *mut f32).add(s), len).fill(br);
                    std::slice::from_raw_parts_mut((g_ptr as *mut f32).add(s), len).fill(bg);
                    std::slice::from_raw_parts_mut((b_ptr as *mut f32).add(s), len).fill(bb);
                }
                if en_rough {
                    std::slice::from_raw_parts_mut((rough_ptr as *mut f32).add(s), len).fill(rough_v);
                }
                if en_metal {
                    std::slice::from_raw_parts_mut((metal_ptr as *mut f32).add(s), len).fill(metal_v);
                }
                if en_em {
                    std::slice::from_raw_parts_mut((em_ptr as *mut f32).add(s), len).fill(em_v);
                }
                if en_height {
                    std::slice::from_raw_parts_mut((height_ptr as *mut f32).add(s), len).fill(height_v);
                    if ao_sub > 0.0 {
                        let ao_slice = std::slice::from_raw_parts_mut((ao_ptr as *mut f32).add(s), len);
                        for v in ao_slice {
                            *v = (*v - ao_sub).clamp(MIN_AO, 1.0);
                        }
                    }
                }
                for &(cp, val) in &custom_ptrs {
                    std::slice::from_raw_parts_mut((cp as *mut f32).add(s), len).fill(val);
                }
            }
        });
        return;
    }

    let r_ptr = ch.r.as_mut_ptr() as usize;
    let g_ptr = ch.g.as_mut_ptr() as usize;
    let b_ptr = ch.b.as_mut_ptr() as usize;
    let ao_ptr = ch.ao.as_mut_ptr() as usize;
    let rough_ptr = ch.rough.as_mut_ptr() as usize;
    let metal_ptr = ch.metal.as_mut_ptr() as usize;
    let height_ptr = ch.height.as_mut_ptr() as usize;
    let em_ptr = ch.em.as_mut_ptr() as usize;
    let custom_ptrs: Vec<usize> = ch.custom.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();

    parallel_for(count, 4096, |s, e| {
        let r_p = r_ptr as *mut f32;
        let g_p = g_ptr as *mut f32;
        let b_p = b_ptr as *mut f32;
        let ao_p = ao_ptr as *mut f32;
        let rough_p = rough_ptr as *mut f32;
        let metal_p = metal_ptr as *mut f32;
        let height_p = height_ptr as *mut f32;
        let em_p = em_ptr as *mut f32;
        macro_rules! run_uniform_mode {
            ($mode_const:expr) => {{
                for i in s..e {
                    unsafe {
                        if en_base {
                            *r_p.add(i) = blend_scalar_mode::<$mode_const>(*r_p.add(i), l.base_r, mask);
                            *g_p.add(i) = blend_scalar_mode::<$mode_const>(*g_p.add(i), l.base_g, mask);
                            *b_p.add(i) = blend_scalar_mode::<$mode_const>(*b_p.add(i), l.base_b, mask);
                        }
                        if en_rough {
                            *rough_p.add(i) = blend_scalar_mode::<$mode_const>(*rough_p.add(i), l.roughness, mask);
                        }
                        if en_metal {
                            *metal_p.add(i) = blend_scalar_mode::<$mode_const>(*metal_p.add(i), l.metallic, mask);
                        }
                        if en_em {
                            *em_p.add(i) = blend_scalar_mode::<$mode_const>(*em_p.add(i), l.emissive, mask);
                        }
                        if en_height {
                            *height_p.add(i) = blend_scalar_mode::<$mode_const>(*height_p.add(i), l.height, mask);
                            *ao_p.add(i) = (*ao_p.add(i) - ao_sub).clamp(MIN_AO, 1.0);
                        }
                        for slot in c_slice {
                            let ci = slot.channel_index as usize;
                            if ci < custom_ptrs.len() {
                                let cp = custom_ptrs[ci] as *mut f32;
                                *cp.add(i) = blend_scalar_mode::<$mode_const>(*cp.add(i), slot.value, mask);
                            }
                        }
                    }
                }
            }};
        }
        match mode {
            0 => run_uniform_mode!(0),
            1 => run_uniform_mode!(1),
            2 => run_uniform_mode!(2),
            3 => run_uniform_mode!(3),
            4 => run_uniform_mode!(4),
            5 => run_uniform_mode!(5),
            6 => run_uniform_mode!(6),
            7 => run_uniform_mode!(7),
            _ => run_uniform_mode!(0),
        }
    });
}

/// Packs the rows of `ch` except the first and last `halo` ones. Without a halo, the rows are the whole texture, which repeats.
#[allow(clippy::too_many_arguments)]
fn pack_pbr_textures_parallel(
    ch: &ChannelSnapshot,
    size: usize,
    halo: usize,
    role_indices: [i32; 5],
    check_emissive: bool,
    check_height: bool,
    out_base: &mut [u32],
    out_aorm: &mut [u32],
    out_emissive: &mut [u32],
    out_normal: &mut [u32],
    out_openpbr: &mut [u32],
) -> PackedRows {
    let skipped = halo * size;
    let count = ch.r.len() - 2 * skipped;
    let rows = count / size;
    let custom_buf = |idx: i32| -> Option<&[f32]> {
        if idx >= 0 && (idx as usize) < ch.custom.len() {
            Some(ch.custom[idx as usize].as_slice())
        } else {
            None
        }
    };
    let opacity_buf = custom_buf(role_indices[0]);
    let coat_buf = custom_buf(role_indices[1]);
    let coat_r_buf = custom_buf(role_indices[2]);
    let fuzz_buf = custom_buf(role_indices[3]);
    let sss_buf = custom_buf(role_indices[4]);

    let has_emissive = AtomicBool::new(false);
    let has_openpbr = AtomicBool::new(false);
    let height_bounds = std::sync::Mutex::new((f32::INFINITY, f32::NEG_INFINITY));

    let base_ptr = out_base.as_mut_ptr() as usize;
    let aorm_ptr = out_aorm.as_mut_ptr() as usize;
    let em_ptr = out_emissive.as_mut_ptr() as usize;
    let openpbr_ptr = out_openpbr.as_mut_ptr() as usize;
    let check_openpbr = coat_buf.is_some() || fuzz_buf.is_some() || sss_buf.is_some();

    parallel_for(count, 4096, |s, e| {
        let bp = base_ptr as *mut u32;
        let ap = aorm_ptr as *mut u32;
        let ep = em_ptr as *mut u32;
        let op = openpbr_ptr as *mut u32;
        let mut local_em = false;
        let mut local_op = false;
        let mut local_min_h = f32::INFINITY;
        let mut local_max_h = f32::NEG_INFINITY;
        for texel in s..e {
            let i = skipped + texel;
            let alpha = opacity_buf.map_or(1.0, |b| b[i]);
            let cr = ch.r[i];
            let cg = ch.g[i];
            let cb = ch.b[i];
            let hv = if check_height {
                let h = ch.height[i];
                local_min_h = local_min_h.min(h);
                local_max_h = local_max_h.max(h);
                h
            } else {
                0.0
            };
            unsafe {
                *bp.add(texel) = pack_rgba(cr, cg, cb, alpha);
                *ap.add(texel) = pack_rgba(ch.ao[i], ch.rough[i], ch.metal[i], hv);
                if check_emissive {
                    let em_v = ch.em[i];
                    if em_v > EMISSIVE_EPSILON {
                        local_em = true;
                        *ep.add(texel) = pack_rgb(cr * em_v, cg * em_v, cb * em_v);
                    } else {
                        *ep.add(texel) = ALPHA_OPAQUE;
                    }
                }
            }
        }
        if check_openpbr {
            for texel in s..e {
                let i = skipped + texel;
                let coat = coat_buf.map_or(0.0, |b| b[i]);
                let fuzz = fuzz_buf.map_or(0.0, |b| b[i]);
                let sss = sss_buf.map_or(0.0, |b| b[i]);
                if coat > LOBE_EPSILON || fuzz > LOBE_EPSILON || sss > LOBE_EPSILON {
                    local_op = true;
                }
                let coat_r = coat_r_buf.map_or(DEFAULT_COAT_ROUGH, |b| b[i]);
                unsafe {
                    *op.add(texel) = pack_rgba(coat, coat_r, fuzz, sss);
                }
            }
        }
        if local_em {
            has_emissive.store(true, Ordering::Relaxed);
        }
        if local_op {
            has_openpbr.store(true, Ordering::Relaxed);
        }
        if check_height && local_min_h <= local_max_h {
            let mut bounds = height_bounds.lock().unwrap();
            if local_min_h < bounds.0 {
                bounds.0 = local_min_h;
            }
            if local_max_h > bounds.1 {
                bounds.1 = local_max_h;
            }
        }
    });

    let (min_h, max_h) = if check_height {
        let (lo, hi) = height_bounds.into_inner().unwrap();
        if lo <= hi { (lo, hi) } else { (0.0, 0.0) }
    } else {
        (0.0, 0.0)
    };
    let packed = PackedRows {
        has_emissive: has_emissive.load(Ordering::Relaxed),
        has_openpbr: has_openpbr.load(Ordering::Relaxed),
        lowest: min_h,
        highest: max_h,
    };
    // With a halo, another band may have the heights that make the texture need normals.
    if check_height && (packed.has_normal() || halo > 0) {
        let norm_ptr = out_normal.as_mut_ptr() as usize;
        let height = &ch.height;
        let last_x = size.saturating_sub(1);
        let flat_normal = pack_rgb(MASK_BIAS, MASK_BIAS, 1.0);
        parallel_for(rows, 16, |y_start, y_end| {
            let np = norm_ptr as *mut u32;
            for y in y_start..y_end {
                // Without a halo, there are as many rows as texels in one.
                let (y_up, y_dn) = if halo > 0 {
                    (y + halo - 1, y + halo + 1)
                } else {
                    (if y == 0 { rows - 1 } else { y - 1 }, if y + 1 >= rows { 0 } else { y + 1 })
                };
                let row_out = y * size;
                let row = row_out + skipped;
                let r_md = &height[row..row + size];
                let r_up = &height[y_up * size..y_up * size + size];
                let r_dn = &height[y_dn * size..y_dn * size + size];
                let shade = |x: usize, xl: usize, xr: usize| -> u32 {
                    let dx = (r_md[xr] - r_md[xl]) * NORMAL_STRENGTH;
                    let dy = (r_dn[x] - r_up[x]) * NORMAL_STRENGTH;
                    if dx == 0.0 && dy == 0.0 {
                        return flat_normal;
                    }
                    let half = MASK_BIAS / (dx * dx + dy * dy + 1.0).sqrt();
                    pack_rgb(-dx * half + MASK_BIAS, -dy * half + MASK_BIAS, half + MASK_BIAS)
                };
                unsafe {
                    if size == 1 {
                        *np.add(row_out) = shade(0, 0, 0);
                    } else {
                        *np.add(row_out) = shade(0, last_x, 1);
                        for x in 1..last_x {
                            *np.add(row_out + x) = shade(x, x - 1, x + 1);
                        }
                        *np.add(row_out + last_x) = shade(last_x, last_x - 1, 0);
                    }
                }
            }
        });
    }

    packed
}

#[inline(always)]
fn blend_scalar_mode<const MODE: u32>(dst: f32, src: f32, alpha: f32) -> f32 {
    let blended = match MODE {
        0 => src,
        1 => dst * src,
        2 => 1.0 - (1.0 - dst) * (1.0 - src),
        3 => {
            if dst < 0.5 {
                2.0 * dst * src
            } else {
                1.0 - 2.0 * (1.0 - dst) * (1.0 - src)
            }
        }
        4 => (1.0 - 2.0 * src) * dst * dst + 2.0 * src * dst,
        5 => (dst + src).min(2.0),
        6 => dst.max(src),
        7 => dst.min(src),
        _ => src,
    };
    (dst * (1.0 - alpha) + blended * alpha).clamp(0.0, 2.0)
}

const MAX_LUT_PERIOD: i32 = 256;
const INV_WEAR_SPAN: f32 = 1.0 / (WEAR_HIGH - WEAR_LOW);

struct LatticeHash {
    p: usize,
    p_pow2: bool,
    p_mask: i32,
    vals: Vec<f32>,
}

#[derive(Clone, Copy)]
struct LatticeRow<'a> {
    r0: &'a [f32],
    r1: &'a [f32],
    sy: f32,
    inv_sy: f32,
    p: usize,
    p_pow2: bool,
    p_mask: i32,
}

impl<'a> LatticeRow<'a> {
    #[inline(always)]
    fn eval_x(&self, x: f32) -> f32 {
        let ix = x.floor() as i32;
        let fx = x - ix as f32;
        let sx = fx * fx * (SMOOTH_A - SMOOTH_B * fx);
        let inv_sx = 1.0 - sx;
        let (x0, x1) = if self.p_pow2 {
            let x0 = (ix & self.p_mask) as usize;
            let x1 = ((ix + 1) & self.p_mask) as usize;
            (x0, x1)
        } else {
            let x0 = wrap_mod(ix, self.p as i32) as usize;
            let x1 = if x0 + 1 == self.p { 0 } else { x0 + 1 };
            (x0, x1)
        };
        let a = self.r0[x0];
        let b = self.r0[x1];
        let c = self.r1[x0];
        let d = self.r1[x1];
        (a * inv_sx + b * sx) * self.inv_sy + (c * inv_sx + d * sx) * self.sy
    }
}

impl LatticeHash {
    fn try_new(period: i32) -> Option<Self> {
        if !(1..=MAX_LUT_PERIOD).contains(&period) {
            return None;
        }
        let pu = period as usize;
        let mut vals = Vec::with_capacity(pu * pu);
        for wy in 0..period {
            let yf = wy as f32;
            for wx in 0..period {
                vals.push(hash2(wx as f32, yf));
            }
        }
        Some(Self {
            p: pu,
            p_pow2: pu.is_power_of_two(),
            p_mask: period - 1,
            vals,
        })
    }

    #[inline(always)]
    fn prepare_row(&self, y: f32) -> LatticeRow<'_> {
        let p = self.p as i32;
        let iy = y.floor() as i32;
        let fy = y - iy as f32;
        let sy = fy * fy * (SMOOTH_A - SMOOTH_B * fy);
        let (y0, y1) = if self.p_pow2 {
            ((iy & self.p_mask) as usize, ((iy + 1) & self.p_mask) as usize)
        } else {
            let y0 = wrap_mod(iy, p) as usize;
            let y1 = if y0 + 1 == self.p { 0 } else { y0 + 1 };
            (y0, y1)
        };
        let r0 = y0 * self.p;
        let r1 = y1 * self.p;
        LatticeRow {
            r0: &self.vals[r0..r0 + self.p],
            r1: &self.vals[r1..r1 + self.p],
            sy,
            inv_sy: 1.0 - sy,
            p: self.p,
            p_pow2: self.p_pow2,
            p_mask: self.p_mask,
        }
    }
}

struct LatticeVoronoi {
    p: usize,
    p_pow2: bool,
    p_mask: i32,
    sites: Vec<[f32; 2]>,
}

#[derive(Clone, Copy)]
struct VoronoiRow<'a> {
    rows: [&'a [[f32; 2]]; 3],
    cys: [f32; 3],
    y: f32,
    p: usize,
    p_pow2: bool,
    p_mask: i32,
}

impl<'a> VoronoiRow<'a> {
    #[inline(always)]
    fn eval_x(&self, x: f32) -> f32 {
        let ix = x.floor() as i32;
        let p = self.p as i32;
        let (wx0, wx1, wx2) = if self.p_pow2 {
            (
                ((ix - 1) & self.p_mask) as usize,
                (ix & self.p_mask) as usize,
                ((ix + 1) & self.p_mask) as usize,
            )
        } else {
            (
                wrap_mod(ix - 1, p) as usize,
                wrap_mod(ix, p) as usize,
                wrap_mod(ix + 1, p) as usize,
            )
        };
        let wxs = [wx0, wx1, wx2];
        let cxs = [(ix - 1) as f32, ix as f32, (ix + 1) as f32];
        let mut min_dist_sq = 4.0f32;
        for row_i in 0..3 {
            let row = self.rows[row_i];
            let cy = self.cys[row_i];
            for col_i in 0..3 {
                let [hx, hy] = row[wxs[col_i]];
                let rx = x - (cxs[col_i] + hx);
                let ry = self.y - (cy + hy);
                let d_sq = rx * rx + ry * ry;
                if d_sq < min_dist_sq {
                    min_dist_sq = d_sq;
                }
            }
        }
        (1.0 - min_dist_sq.sqrt()).clamp(0.0, 1.0)
    }
}

impl LatticeVoronoi {
    fn try_new(period: i32) -> Option<Self> {
        if !(1..=MAX_LUT_PERIOD).contains(&period) {
            return None;
        }
        let pu = period as usize;
        let mut sites = Vec::with_capacity(pu * pu);
        for wy in 0..period {
            let yf = wy as f32;
            for wx in 0..period {
                let xf = wx as f32;
                sites.push([hash2(xf, yf), hash2(xf + VORONOI_OFF_X, yf + VORONOI_OFF_Y)]);
            }
        }
        Some(Self {
            p: pu,
            p_pow2: pu.is_power_of_two(),
            p_mask: period - 1,
            sites,
        })
    }

    #[inline(always)]
    fn prepare_row(&self, y: f32) -> VoronoiRow<'_> {
        let p = self.p as i32;
        let iy = y.floor() as i32;
        let wrap = |c: i32| {
            if self.p_pow2 {
                (c & self.p_mask) as usize
            } else {
                wrap_mod(c, p) as usize
            }
        };
        let r0 = wrap(iy - 1) * self.p;
        let r1 = wrap(iy) * self.p;
        let r2 = wrap(iy + 1) * self.p;
        VoronoiRow {
            rows: [
                &self.sites[r0..r0 + self.p],
                &self.sites[r1..r1 + self.p],
                &self.sites[r2..r2 + self.p],
            ],
            cys: [(iy - 1) as f32, iy as f32, (iy + 1) as f32],
            y,
            p: self.p,
            p_pow2: self.p_pow2,
            p_mask: self.p_mask,
        }
    }
}

struct LayerPatternLut {
    layer: DittoMatEvalLayer,
    has_pattern: bool,
    has_mask: bool,
    sc: f32,
    p: i32,
    mask_bias: f32,
    mask_contrast_scale: f32,
    octaves: [Option<LatticeHash>; FBM_OCTAVES],
    voronoi_grid: Option<LatticeVoronoi>,
    warp_p: i32,
    warp_grid: Option<LatticeHash>,
}

struct LayerPatternRow<'a> {
    lut: &'a LayerPatternLut,
    v: f32,
    vy: f32,
    octaves: [Option<LatticeRow<'a>>; FBM_OCTAVES],
    voronoi_row: Option<VoronoiRow<'a>>,
    warp_row: Option<LatticeRow<'a>>,
}

impl LayerPatternLut {
    fn new(layer: DittoMatEvalLayer) -> Self {
        let has_pattern = !matches!(layer.kind, 0 | 1 | 2) && layer.generator != 0;
        let has_mask = layer.mask_kind != 0;
        let sc = layer.scale.max(1.0).round_ties_even();
        let p = (sc as i32).max(1);
        let need_fbm = (has_pattern && matches!(layer.generator, 2 | 5)) || (has_mask && matches!(layer.mask_kind, 1 | 2));
        let need_two = has_pattern && layer.generator == 4;
        let need_one = (has_pattern && layer.generator == 1) || (has_mask && layer.mask_kind == 3);
        let oct_count = if need_fbm { FBM_OCTAVES } else if need_two { 2 } else if need_one { 1 } else { 0 };
        let octaves = std::array::from_fn(|oct| {
            if oct < oct_count {
                p.checked_shl(oct as u32).and_then(LatticeHash::try_new)
            } else {
                None
            }
        });
        let voronoi_grid = if has_pattern && layer.generator == 3 { LatticeVoronoi::try_new(p) } else { None };
        let warp_p = (p / 2).max(1);
        let warp_grid = if has_pattern && layer.generator == 6 { LatticeHash::try_new(warp_p) } else { None };
        Self {
            layer,
            has_pattern,
            has_mask,
            sc,
            p,
            mask_bias: 1.0 - layer.mask_balance,
            mask_contrast_scale: 1.0 + layer.mask_contrast * MASK_CONTRAST_GAIN,
            octaves,
            voronoi_grid,
            warp_p,
            warp_grid,
        }
    }

    #[inline(always)]
    fn prepare_row(&self, v: f32) -> LayerPatternRow<'_> {
        let vy = v * self.sc;
        let octaves = std::array::from_fn(|oct| {
            let freq = (1u32 << oct) as f32;
            self.octaves[oct].as_ref().map(|g| g.prepare_row(vy * freq))
        });
        let voronoi_row = self.voronoi_grid.as_ref().map(|g| g.prepare_row(vy));
        let warp_row = self.warp_grid.as_ref().map(|g| g.prepare_row(v * self.warp_p as f32));
        LayerPatternRow {
            lut: self,
            v,
            vy,
            octaves,
            voronoi_row,
            warp_row,
        }
    }
}

impl<'a> LayerPatternRow<'a> {
    #[inline(always)]
    fn value_noise_oct(&self, x: f32, y: f32, period: i32, oct: usize) -> f32 {
        match &self.octaves[oct] {
            Some(row) => row.eval_x(x),
            None => value_noise(x, y, period),
        }
    }

    #[inline(always)]
    fn fbm_fast(&self, ux: f32) -> f32 {
        let mut sum = 0.0f32;
        let mut amp = 0.5f32;
        let mut freq = 1.0f32;
        let mut p = self.lut.p;
        for oct in 0..FBM_OCTAVES {
            sum += self.value_noise_oct(ux * freq, self.vy * freq, p, oct) * amp;
            freq *= 2.0;
            p *= 2;
            amp *= MASK_BIAS;
        }
        sum.clamp(0.0, 1.0)
    }

    #[inline(always)]
    fn sample_x(&self, u: f32) -> f32 {
        let lut = self.lut;
        let ux = u * lut.sc;
        let vy = self.vy;
        let mut fbm_cached: Option<f32> = None;
        let mut oct0_cached: Option<f32> = None;
        let pat = if lut.has_pattern {
            match lut.layer.generator {
                1 => {
                    let v0 = self.value_noise_oct(ux, vy, lut.p, 0);
                    oct0_cached = Some(v0);
                    v0
                }
                2 => {
                    let f = self.fbm_fast(ux);
                    fbm_cached = Some(f);
                    f
                }
                3 => match &self.voronoi_row {
                    Some(g) => g.eval_x(ux),
                    None => voronoi(ux, vy, lut.p),
                },
                4 => {
                    let v0 = self.value_noise_oct(ux, vy, lut.p, 0);
                    oct0_cached = Some(v0);
                    let n = v0 * WEAR_COARSE_W
                        + self.value_noise_oct(ux * 2.0, vy * 2.0, lut.p * 2, 1) * WEAR_FINE_W;
                    ((n - WEAR_LOW) * INV_WEAR_SPAN).clamp(0.0, 1.0)
                }
                5 => {
                    let f = self.fbm_fast(ux);
                    fbm_cached = Some(f);
                    (1.0 - f * DIRT_GAIN).clamp(0.0, 1.0)
                }
                6 => {
                    let wpf = lut.warp_p as f32;
                    let warp = match &self.warp_row {
                        Some(g) => g.eval_x(u * wpf),
                        None => value_noise(u * wpf, self.v * wpf, lut.warp_p),
                    } * STRIPE_WARP_AMP;
                    MASK_BIAS + MASK_BIAS * ((ux + warp) * TWO_PI).sin()
                }
                7 => bricks(ux, vy),
                8 => {
                    let cx = ux.floor() as i32;
                    let cy = vy.floor() as i32;
                    if ((cx + cy) & 1) == 0 { 1.0 } else { 0.0 }
                }
                _ => 1.0,
            }
        } else {
            1.0
        };
        let mask = if lut.has_mask {
            let raw = match lut.layer.mask_kind {
                1 => {
                    let f = fbm_cached.unwrap_or_else(|| self.fbm_fast(ux));
                    f * WEAR_COARSE_W + self.value_noise_oct(ux * 2.0, vy * 2.0, lut.p * 2, 1) * WEAR_FINE_W
                }
                2 => 1.0 - fbm_cached.unwrap_or_else(|| self.fbm_fast(ux)),
                3 => oct0_cached.unwrap_or_else(|| self.value_noise_oct(ux, vy, lut.p, 0)),
                4 => self.v,
                _ => 1.0,
            };
            let clamped = ((raw - lut.mask_bias) * lut.mask_contrast_scale + MASK_BIAS).clamp(0.0, 1.0);
            if lut.layer.mask_invert != 0 { 1.0 - clamped } else { clamped }
        } else {
            1.0
        };
        pat * mask
    }
}

#[inline(always)]
fn voronoi(x: f32, y: f32, period: i32) -> f32 {
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let mut min_dist_sq = 4.0f32;
    for dy in -1..=1 {
        for dx in -1..=1 {
            let cx = ix + dx;
            let cy = iy + dy;
            let wx = wrap_mod(cx, period) as f32;
            let wy = wrap_mod(cy, period) as f32;
            let px = (cx as f32) + hash2(wx, wy);
            let py = (cy as f32) + hash2(wx + VORONOI_OFF_X, wy + VORONOI_OFF_Y);
            let rx = x - px;
            let ry = y - py;
            let d_sq = rx * rx + ry * ry;
            if d_sq < min_dist_sq {
                min_dist_sq = d_sq;
            }
        }
    }
    (1.0 - min_dist_sq.sqrt()).clamp(0.0, 1.0)
}

#[inline(always)]
fn bricks(x: f32, y: f32) -> f32 {
    let row = y.floor() as i32;
    let bx = x + if (row & 1) != 0 { MASK_BIAS } else { 0.0 };
    let fx = bx - bx.floor();
    let fy = y - y.floor();
    if (BRICK_MIN_X..=BRICK_MAX_X).contains(&fx) && (BRICK_MIN_Y..=BRICK_MAX_Y).contains(&fy) {
        1.0
    } else {
        0.0
    }
}

#[inline(always)]
fn value_noise(x: f32, y: f32, period: i32) -> f32 {
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let fx = x - (ix as f32);
    let fy = y - (iy as f32);
    let sx = fx * fx * (SMOOTH_A - SMOOTH_B * fx);
    let sy = fy * fy * (SMOOTH_A - SMOOTH_B * fy);
    let x0 = wrap_mod(ix, period) as f32;
    let x1 = wrap_mod(ix + 1, period) as f32;
    let y0 = wrap_mod(iy, period) as f32;
    let y1 = wrap_mod(iy + 1, period) as f32;
    let a = hash2(x0, y0);
    let b = hash2(x1, y0);
    let c = hash2(x0, y1);
    let d = hash2(x1, y1);
    (a * (1.0 - sx) + b * sx) * (1.0 - sy) + (c * (1.0 - sx) + d * sx) * sy
}

#[inline(always)]
fn wrap_mod(v: i32, period: i32) -> i32 {
    if (v as u32) < (period as u32) {
        return v;
    }
    let r = v % period;
    if r < 0 { r + period } else { r }
}

#[inline(always)]
fn hash2(x: f32, y: f32) -> f32 {
    let raw = (x * HASH_A + y * HASH_B).sin() * HASH_MULT;
    raw - raw.floor()
}

#[inline(always)]
fn pack_rgb(r: f32, g: f32, b: f32) -> u32 {
    let ri = (r.clamp(0.0, 1.0) * MAX_BYTE) as u32;
    let gi = (g.clamp(0.0, 1.0) * MAX_BYTE) as u32;
    let bi = (b.clamp(0.0, 1.0) * MAX_BYTE) as u32;
    ALPHA_OPAQUE | (ri << 16) | (gi << 8) | bi
}

#[inline(always)]
fn pack_rgba(r: f32, g: f32, b: f32, a: f32) -> u32 {
    let ri = (r.clamp(0.0, 1.0) * MAX_BYTE) as u32;
    let gi = (g.clamp(0.0, 1.0) * MAX_BYTE) as u32;
    let bi = (b.clamp(0.0, 1.0) * MAX_BYTE) as u32;
    let ai = (a.clamp(0.0, 1.0) * MAX_BYTE) as u32;
    (ai << 24) | (ri << 16) | (gi << 8) | bi
}

#[inline(always)]
fn mix64(h: u64, v: u64) -> u64 {
    (h ^ v).wrapping_mul(0x1000_0000_01b3)
}

fn hash_base_state(size: u32, custom_defaults: &[f32]) -> u64 {
    let mut h = mix64(0xcbf2_9ce4_8422_2325, size as u64);
    h = mix64(h, custom_defaults.len() as u64);
    for &d in custom_defaults {
        h = mix64(h, d.to_bits() as u64);
    }
    h
}

fn hash_pattern_key(size: u32, layer: &DittoMatEvalLayer) -> u64 {
    let mut h = mix64(0x9e37_79b9_7f4a_7c15, size as u64);
    h = mix64(h, layer.kind as u64);
    h = mix64(h, layer.generator as u64);
    h = mix64(h, layer.mask_kind as u64);
    h = mix64(h, layer.mask_invert as u64);
    h = mix64(h, layer.scale.to_bits() as u64);
    h = mix64(h, layer.mask_balance.to_bits() as u64);
    h = mix64(h, layer.mask_contrast.to_bits() as u64);
    h
}

fn hash_layer_step(prev: u64, layer: &DittoMatEvalLayer, custom_slots: &[DittoMatCustomSlot]) -> u64 {
    let mut h = mix64(prev, layer.kind as u64);
    h = mix64(h, layer.blend_mode as u64);
    h = mix64(h, layer.generator as u64);
    h = mix64(h, layer.mask_kind as u64);
    h = mix64(h, layer.enable_flags as u64);
    h = mix64(h, layer.mask_invert as u64);
    h = mix64(h, layer.opacity.to_bits() as u64);
    h = mix64(h, layer.base_r.to_bits() as u64);
    h = mix64(h, layer.base_g.to_bits() as u64);
    h = mix64(h, layer.base_b.to_bits() as u64);
    h = mix64(h, layer.roughness.to_bits() as u64);
    h = mix64(h, layer.metallic.to_bits() as u64);
    h = mix64(h, layer.height.to_bits() as u64);
    h = mix64(h, layer.emissive.to_bits() as u64);
    h = mix64(h, layer.scale.to_bits() as u64);
    h = mix64(h, layer.mask_balance.to_bits() as u64);
    h = mix64(h, layer.mask_contrast.to_bits() as u64);
    let c_start = (layer.custom_offset as usize).min(custom_slots.len());
    let c_end = c_start.saturating_add(layer.custom_count as usize).min(custom_slots.len());
    h = mix64(h, (c_end - c_start) as u64);
    for slot in &custom_slots[c_start..c_end] {
        h = mix64(h, ((slot.channel_index as u64) << 32) | (slot.value.to_bits() as u64));
    }
    h
}

fn hash_result_key(stack_hash: u64, role_indices: [i32; 5], solo_custom_idx: i32) -> u64 {
    let mut h = mix64(stack_hash, solo_custom_idx as u64);
    for r in role_indices {
        h = mix64(h, r as u64);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    fn copper_layers() -> Vec<DittoMatEvalLayer> {
        let all_en = DITTOMAT_ENABLE_BASE_COLOR
            | DITTOMAT_ENABLE_ROUGHNESS
            | DITTOMAT_ENABLE_METALLIC
            | DITTOMAT_ENABLE_HEIGHT
            | DITTOMAT_ENABLE_EMISSIVE;
        vec![
            DittoMatEvalLayer {
                kind: 0, // Fill
                blend_mode: 0,
                generator: 0,
                mask_kind: 0,
                enable_flags: all_en,
                mask_invert: 0,
                opacity: 1.0,
                base_r: 0.85,
                base_g: 0.50,
                base_b: 0.36,
                roughness: 0.28,
                metallic: 0.95,
                height: 0.0,
                emissive: 0.0,
                scale: 6.0,
                mask_balance: 0.5,
                mask_contrast: 0.6,
                custom_offset: 0,
                custom_count: 0,
                _pad: 0,
            },
            DittoMatEvalLayer {
                kind: 4, // Generator
                blend_mode: 0,
                generator: 4, // EdgeWear
                mask_kind: 1, // Curvature
                enable_flags: all_en,
                mask_invert: 0,
                opacity: 0.42,
                base_r: 0.34,
                base_g: 0.64,
                base_b: 0.56,
                roughness: 0.72,
                metallic: 0.12,
                height: 0.24,
                emissive: 0.0,
                scale: 7.0,
                mask_balance: 0.5,
                mask_contrast: 0.6,
                custom_offset: 0,
                custom_count: 0,
                _pad: 0,
            },
            DittoMatEvalLayer {
                kind: 4, // Generator
                blend_mode: 1, // Multiply
                generator: 3, // Voronoi
                mask_kind: 3, // Noise
                enable_flags: all_en,
                mask_invert: 0,
                opacity: 0.30,
                base_r: 0.60,
                base_g: 0.58,
                base_b: 0.52,
                roughness: 0.85,
                metallic: 0.05,
                height: 0.15,
                emissive: 0.0,
                scale: 9.0,
                mask_balance: 0.5,
                mask_contrast: 0.5,
                custom_offset: 0,
                custom_count: 0,
                _pad: 0,
            },
        ]
    }

    #[test]
    fn dag_cache_separates_cold_unchanged_hit_scalar_edit_and_generator_edit() {
        let mut engine = DittoMatEvaluatorEngine::default();
        let size = 64u32;
        let count = (size * size) as usize;
        let mut base = vec![0u32; count];
        let mut aorm = vec![0u32; count];
        let mut em = vec![0u32; count];
        let mut norm = vec![0u32; count];
        let mut openpbr = vec![0u32; count];
        let mut layers = copper_layers();

        // 1. Cold evaluation: blends all 3 layers, computes 2 procedural patterns.
        let flags = engine
            .evaluate(size, &layers, &[], &[], [-1; 5], -1, &mut base, &mut aorm, &mut em, &mut norm, &mut openpbr)
            .unwrap();
        assert_ne!(flags & DITTOMAT_FLAG_HAS_NORMAL, 0, "Height variation must produce Sobel normal map");
        let s_cold = engine.stats();
        assert_eq!(s_cold.cache_hits, 0);
        assert_eq!(s_cold.prefix_layers_reused, 0);
        assert_eq!(s_cold.layers_blended, 3);
        assert_eq!(s_cold.patterns_computed, 2);
        assert_eq!(s_cold.packs_computed, 1);

        // 2. Unchanged repeat evaluation: O(1) full cache hit, 0 layers blended, 0 patterns computed!
        engine.reset_stats();
        let mut base2 = vec![0u32; count];
        let mut aorm2 = vec![0u32; count];
        let mut norm2 = vec![0u32; count];
        let flags2 = engine
            .evaluate(size, &layers, &[], &[], [-1; 5], -1, &mut base2, &mut aorm2, &mut em, &mut norm2, &mut openpbr)
            .unwrap();
        assert_eq!(flags, flags2);
        assert_eq!(base, base2);
        assert_eq!(aorm, aorm2);
        assert_eq!(norm, norm2);
        let s_hit = engine.stats();
        assert_eq!(s_hit.cache_hits, 1);
        assert_eq!(s_hit.layers_blended, 0);
        assert_eq!(s_hit.patterns_computed, 0);
        assert_eq!(s_hit.packs_computed, 0);

        // 3. Single-layer scalar edit on top layer (roughness + opacity): reuses 2 lower prefix layers
        //    AND reuses top layer's procedural Voronoi×Noise pattern (0 patterns computed!).
        engine.reset_stats();
        layers[2].roughness = 0.42;
        layers[2].opacity = 0.55;
        engine
            .evaluate(size, &layers, &[], &[], [-1; 5], -1, &mut base2, &mut aorm2, &mut em, &mut norm2, &mut openpbr)
            .unwrap();
        let s_scalar = engine.stats();
        assert_eq!(s_scalar.cache_hits, 0);
        assert_eq!(s_scalar.prefix_layers_reused, 2, "Must reuse layers 0..2 via prefix DAG cache");
        assert_eq!(s_scalar.layers_blended, 1, "Must only blend edited top layer");
        assert_eq!(s_scalar.patterns_computed, 0, "Scalar edit must reuse cached pattern×mask");
        assert_eq!(s_scalar.patterns_reused, 1);

        // 4. Verify output parity against a cold uncached evaluation of the edited stack!
        let mut cold_engine = DittoMatEvaluatorEngine::default();
        let mut ref_base = vec![0u32; count];
        let mut ref_aorm = vec![0u32; count];
        let mut ref_norm = vec![0u32; count];
        cold_engine
            .evaluate(size, &layers, &[], &[], [-1; 5], -1, &mut ref_base, &mut ref_aorm, &mut em, &mut ref_norm, &mut openpbr)
            .unwrap();
        assert_eq!(base2, ref_base, "Prefix-cached base_color must be bit-identical to cold eval");
        assert_eq!(aorm2, ref_aorm, "Prefix-cached AORM must be bit-identical to cold eval");
        assert_eq!(norm2, ref_norm, "Prefix-cached normal must be bit-identical to cold eval");

        // 5. Single-layer generator/scale edit on top layer: reuses 2 lower layers, recomputes 1 pattern.
        engine.reset_stats();
        layers[2].scale = 12.0;
        engine
            .evaluate(size, &layers, &[], &[], [-1; 5], -1, &mut base2, &mut aorm2, &mut em, &mut norm2, &mut openpbr)
            .unwrap();
        let s_gen = engine.stats();
        assert_eq!(s_gen.prefix_layers_reused, 2);
        assert_eq!(s_gen.layers_blended, 1);
        assert_eq!(s_gen.patterns_computed, 1);
    }

    #[test]
    fn large_materials_are_the_same_in_bands() {
        let defaults = [1.0f32, 0.0, 0.2, 0.0, 0.0];
        let slots = [DittoMatCustomSlot { channel_index: 1, value: 0.8 }, DittoMatCustomSlot { channel_index: 0, value: 0.5 }];
        let mut glowing = copper_layers();
        glowing[2].emissive = 0.7;
        glowing[2].custom_count = slots.len() as u32;
        let flat = copper_layers()[..1].to_vec();
        for (size, layers) in [(512u32, &glowing), (300, &glowing), (512, &flat)] {
            let evaluate = |budget: usize| {
                let mut out = vec![vec![0u32; (size * size) as usize]; 5];
                let [base, aorm, emissive, normal, lobes] = &mut out[..] else { unreachable!() };
                let mut engine = DittoMatEvaluatorEngine::with_budget_bytes(budget);
                let flags = engine
                    .evaluate(size, layers, &defaults, &slots, [0, 1, 2, 3, 4], -1, base, aorm, emissive, normal, lobes)
                    .unwrap();
                if flags & DITTOMAT_FLAG_HAS_NORMAL == 0 {
                    out.remove(3);
                }
                (flags, engine.stats(), out)
            };
            let (whole, bands) = (evaluate(1 << 30), evaluate(0));
            assert!(whole == bands, "{size} px, {} layers", layers.len());
        }
    }

    #[test]
    fn openpbr_custom_channels_and_cache_budget_eviction() {
        let mut engine = DittoMatEvaluatorEngine::with_budget_bytes(1024 * 1024);
        let size = 16u32;
        let count = (size * size) as usize;
        let defaults = [1.0f32, 0.0, 0.2, 0.0, 0.0]; // opacity, coat, coat_rough, sheen, sss
        let slots = [
            DittoMatCustomSlot { channel_index: 0, value: 0.5 },
            DittoMatCustomSlot { channel_index: 1, value: 0.8 },
            DittoMatCustomSlot { channel_index: 2, value: 0.2 },
            DittoMatCustomSlot { channel_index: 3, value: 0.6 },
            DittoMatCustomSlot { channel_index: 4, value: 0.4 },
        ];
        let layer = DittoMatEvalLayer {
            kind: 0,
            enable_flags: DITTOMAT_ENABLE_BASE_COLOR,
            opacity: 1.0,
            base_r: 0.5,
            base_g: 0.5,
            base_b: 0.5,
            custom_offset: 0,
            custom_count: slots.len() as u32,
            ..Default::default()
        };
        let mut base = vec![0u32; count];
        let mut aorm = vec![0u32; count];
        let mut em = vec![0u32; count];
        let mut norm = vec![0u32; count];
        let mut openpbr = vec![0u32; count];
        let flags = engine
            .evaluate(size, &[layer], &defaults, &slots, [0, 1, 2, 3, 4], -1, &mut base, &mut aorm, &mut em, &mut norm, &mut openpbr)
            .unwrap();
        assert_ne!(flags & DITTOMAT_FLAG_HAS_OPENPBR, 0);
        let px = openpbr[0];
        assert_eq!((px >> 24) & 0xFF, 102); // sss 0.4
        assert_eq!((px >> 16) & 0xFF, 204); // coat 0.8
        assert_eq!((px >> 8) & 0xFF, 51); // coat_r 0.2
        assert_eq!(px & 0xFF, 153); // fuzz 0.6
        assert_eq!((base[0] >> 24) & 0xFF, 127); // opacity 0.5
        assert!(engine.cache_bytes() <= 1024 * 1024);
    }
}
