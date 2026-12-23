//! 16-core `parallel_for` procedural `.dittomat` layer-stack evaluator with bounded DAG caching
//! (full-result cache, per-layer prefix snapshots, and per-layer procedural pattern×mask cache).

use std::collections::HashMap;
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

impl ChannelSnapshot {
    fn new(count: usize, custom_defaults: &[f32]) -> Self {
        Self {
            r: vec![DEFAULT_BASE; count],
            g: vec![DEFAULT_BASE; count],
            b: vec![DEFAULT_BASE; count],
            ao: vec![1.0; count],
            rough: vec![DEFAULT_ROUGH; count],
            metal: vec![0.0; count],
            height: vec![0.0; count],
            em: vec![0.0; count],
            custom: custom_defaults
                .iter()
                .map(|&d| vec![d.clamp(0.0, 1.0); count])
                .collect(),
        }
    }

    fn approx_bytes(&self) -> usize {
        (8 + self.custom.len()) * self.r.len() * std::mem::size_of::<f32>()
    }
}

struct CachedPattern {
    data: Vec<f32>,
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
    patterns: HashMap<u64, CachedPattern>,
    prefixes: HashMap<u64, CachedPrefix>,
    results: HashMap<u64, CachedPackedResult>,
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
            patterns: HashMap::new(),
            prefixes: HashMap::new(),
            results: HashMap::new(),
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
            out_base[..count].copy_from_slice(&hit.base[..count]);
            if solo_custom_idx < 0 {
                if out_aorm.len() >= count && hit.aorm.len() >= count {
                    out_aorm[..count].copy_from_slice(&hit.aorm[..count]);
                }
                if (hit.flags & DITTOMAT_FLAG_HAS_EMISSIVE) != 0 && out_emissive.len() >= count && hit.emissive.len() >= count {
                    out_emissive[..count].copy_from_slice(&hit.emissive[..count]);
                }
                if (hit.flags & DITTOMAT_FLAG_HAS_NORMAL) != 0 && out_normal.len() >= count && hit.normal.len() >= count {
                    out_normal[..count].copy_from_slice(&hit.normal[..count]);
                }
                if (hit.flags & DITTOMAT_FLAG_HAS_OPENPBR) != 0 && out_openpbr.len() >= count && hit.openpbr.len() >= count {
                    out_openpbr[..count].copy_from_slice(&hit.openpbr[..count]);
                }
            }
            return Ok(hit.flags);
        }

        // 2. Find deepest cached prefix snapshot 0..=layers.len() to skip unchanged lower layers!
        let mut start_layer = 0usize;
        let mut channels = None;
        for idx in (1..=layers.len()).rev() {
            let pkey = prefix_hashes[idx];
            if let Some(pre) = self.prefixes.get_mut(&pkey) {
                pre.last_used = now;
                channels = Some(pre.snapshot.clone());
                start_layer = idx;
                self.stats.prefix_layers_reused += idx as u64;
                break;
            }
        }
        let mut ch = channels.unwrap_or_else(|| ChannelSnapshot::new(count, custom_defaults));

        // 3. Evaluate remaining layers start_layer..layers.len() using cached/parallel pattern×mask.
        for li in start_layer..layers.len() {
            let layer = &layers[li];
            let opacity = layer.opacity.clamp(0.0, 1.0);
            if opacity > 0.0 {
                let needs_pattern = layer_needs_pattern_buffer(layer);
                if needs_pattern {
                    let pat_key = hash_pattern_key(size, layer);
                    let pat_tick = self.next_tick();
                    let pat_data: Vec<f32> = if let Some(entry) = self.patterns.get_mut(&pat_key) {
                        entry.last_used = pat_tick;
                        self.stats.patterns_reused += 1;
                        entry.data.clone()
                    } else {
                        let computed = compute_layer_pattern_parallel(sz, layer);
                        self.stats.patterns_computed += 1;
                        let bytes = computed.len() * std::mem::size_of::<f32>();
                        if bytes <= self.max_cache_bytes / 2 {
                            self.evict_if_needed(bytes);
                            self.cache_bytes += bytes;
                            self.patterns.insert(
                                pat_key,
                                CachedPattern {
                                    data: computed.clone(),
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
                            snapshot: ch.clone(),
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
            flags = pack_pbr_textures_parallel(
                &ch,
                sz,
                role_indices,
                out_base,
                out_aorm,
                out_emissive,
                out_normal,
                out_openpbr,
            );
        }

        // 5. Store final packed result in bounded cache for instant unchanged hits.
        let mut cached = CachedPackedResult {
            base: out_base[..count].to_vec(),
            aorm: if solo_custom_idx < 0 { out_aorm[..count].to_vec() } else { Vec::new() },
            emissive: if solo_custom_idx < 0 && (flags & DITTOMAT_FLAG_HAS_EMISSIVE) != 0 {
                out_emissive[..count].to_vec()
            } else {
                Vec::new()
            },
            normal: if solo_custom_idx < 0 && (flags & DITTOMAT_FLAG_HAS_NORMAL) != 0 {
                out_normal[..count].to_vec()
            } else {
                Vec::new()
            },
            openpbr: if solo_custom_idx < 0 && (flags & DITTOMAT_FLAG_HAS_OPENPBR) != 0 {
                out_openpbr[..count].to_vec()
            } else {
                Vec::new()
            },
            flags,
            last_used: self.next_tick(),
        };
        let res_bytes = cached.approx_bytes();
        if res_bytes <= self.max_cache_bytes / 2 {
            self.evict_if_needed(res_bytes);
            cached.last_used = self.next_tick();
            self.cache_bytes += res_bytes;
            self.results.insert(result_key, cached);
        }

        Ok(flags)
    }
}

#[inline]
fn layer_needs_pattern_buffer(layer: &DittoMatEvalLayer) -> bool {
    let is_fill_like = matches!(layer.kind, 0 | 1 | 2);
    let has_gen = !is_fill_like && layer.generator != 0;
    let has_mask = layer.mask_kind != 0;
    has_gen || has_mask
}

fn compute_layer_pattern_parallel(size: usize, layer: &DittoMatEvalLayer) -> Vec<f32> {
    let count = size * size;
    let mut out = vec![0.0f32; count];
    let inv = 1.0f32 / (size as f32);
    let out_ptr = out.as_mut_ptr() as usize;
    let l = *layer;
    parallel_for(size, 16, |y_start, y_end| {
        let dst = out_ptr as *mut f32;
        for y in y_start..y_end {
            let v = (y as f32 + MASK_BIAS) * inv;
            let row = y * size;
            for x in 0..size {
                let u = (x as f32 + MASK_BIAS) * inv;
                let pat = sample_pattern(&l, u, v);
                let lmask = sample_layer_mask(&l, u, v);
                unsafe {
                    *dst.add(row + x) = pat * lmask;
                }
            }
        }
    });
    out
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
        for i in s..e {
            let mask = (pattern[i] * opacity).clamp(0.0, 1.0);
            if mask <= 0.0 {
                continue;
            }
            unsafe {
                if en_base {
                    *r_p.add(i) = blend_scalar(*r_p.add(i), l.base_r, mode, mask);
                    *g_p.add(i) = blend_scalar(*g_p.add(i), l.base_g, mode, mask);
                    *b_p.add(i) = blend_scalar(*b_p.add(i), l.base_b, mode, mask);
                }
                if en_rough {
                    *rough_p.add(i) = blend_scalar(*rough_p.add(i), l.roughness, mode, mask);
                }
                if en_metal {
                    *metal_p.add(i) = blend_scalar(*metal_p.add(i), l.metallic, mode, mask);
                }
                if en_em {
                    *em_p.add(i) = blend_scalar(*em_p.add(i), l.emissive, mode, mask);
                }
                if en_height {
                    *height_p.add(i) = blend_scalar(*height_p.add(i), l.height, mode, mask);
                    *ao_p.add(i) = (*ao_p.add(i) - ao_sub * mask).clamp(MIN_AO, 1.0);
                }
                for slot in c_slice {
                    let ci = slot.channel_index as usize;
                    if ci < custom_ptrs.len() {
                        let cp = custom_ptrs[ci] as *mut f32;
                        *cp.add(i) = blend_scalar(*cp.add(i), slot.value, mode, mask);
                    }
                }
            }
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
    let ao_sub = l.height.abs() * mask * AO_HEIGHT_STRENGTH;

    parallel_for(count, 4096, |s, e| {
        let r_p = r_ptr as *mut f32;
        let g_p = g_ptr as *mut f32;
        let b_p = b_ptr as *mut f32;
        let ao_p = ao_ptr as *mut f32;
        let rough_p = rough_ptr as *mut f32;
        let metal_p = metal_ptr as *mut f32;
        let height_p = height_ptr as *mut f32;
        let em_p = em_ptr as *mut f32;
        for i in s..e {
            unsafe {
                if en_base {
                    *r_p.add(i) = blend_scalar(*r_p.add(i), l.base_r, mode, mask);
                    *g_p.add(i) = blend_scalar(*g_p.add(i), l.base_g, mode, mask);
                    *b_p.add(i) = blend_scalar(*b_p.add(i), l.base_b, mode, mask);
                }
                if en_rough {
                    *rough_p.add(i) = blend_scalar(*rough_p.add(i), l.roughness, mode, mask);
                }
                if en_metal {
                    *metal_p.add(i) = blend_scalar(*metal_p.add(i), l.metallic, mode, mask);
                }
                if en_em {
                    *em_p.add(i) = blend_scalar(*em_p.add(i), l.emissive, mode, mask);
                }
                if en_height {
                    *height_p.add(i) = blend_scalar(*height_p.add(i), l.height, mode, mask);
                    *ao_p.add(i) = (*ao_p.add(i) - ao_sub).clamp(MIN_AO, 1.0);
                }
                for slot in c_slice {
                    let ci = slot.channel_index as usize;
                    if ci < custom_ptrs.len() {
                        let cp = custom_ptrs[ci] as *mut f32;
                        *cp.add(i) = blend_scalar(*cp.add(i), slot.value, mode, mask);
                    }
                }
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn pack_pbr_textures_parallel(
    ch: &ChannelSnapshot,
    size: usize,
    role_indices: [i32; 5],
    out_base: &mut [u32],
    out_aorm: &mut [u32],
    out_emissive: &mut [u32],
    out_normal: &mut [u32],
    out_openpbr: &mut [u32],
) -> u32 {
    let count = size * size;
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
        for i in s..e {
            let alpha = opacity_buf.map_or(1.0, |b| b[i]);
            let cr = ch.r[i];
            let cg = ch.g[i];
            let cb = ch.b[i];
            let em_v = ch.em[i];
            unsafe {
                *bp.add(i) = pack_rgba(cr, cg, cb, alpha);
                *ap.add(i) = pack_rgba(ch.ao[i], ch.rough[i], ch.metal[i], ch.height[i]);
                if em_v > EMISSIVE_EPSILON {
                    local_em = true;
                    *ep.add(i) = pack_rgb(cr * em_v, cg * em_v, cb * em_v);
                } else {
                    *ep.add(i) = ALPHA_OPAQUE;
                }
                if check_openpbr {
                    let coat = coat_buf.map_or(0.0, |b| b[i]);
                    let fuzz = fuzz_buf.map_or(0.0, |b| b[i]);
                    let sss = sss_buf.map_or(0.0, |b| b[i]);
                    if coat > LOBE_EPSILON || fuzz > LOBE_EPSILON || sss > LOBE_EPSILON {
                        local_op = true;
                    }
                    let coat_r = coat_r_buf.map_or(DEFAULT_COAT_ROUGH, |b| b[i]);
                    *op.add(i) = pack_rgba(coat, coat_r, fuzz, sss);
                }
            }
        }
        if local_em {
            has_emissive.store(true, Ordering::Relaxed);
        }
        if local_op {
            has_openpbr.store(true, Ordering::Relaxed);
        }
    });

    // Check height range for Sobel normal map.
    let mut min_h = ch.height[0];
    let mut max_h = ch.height[0];
    for &hv in &ch.height {
        if hv < min_h {
            min_h = hv;
        }
        if hv > max_h {
            max_h = hv;
        }
    }
    let has_normal = (max_h - min_h) >= NORMAL_EPS;
    if has_normal {
        let mask = size - 1;
        let power_of_two = (size & mask) == 0;
        let norm_ptr = out_normal.as_mut_ptr() as usize;
        let height = &ch.height;
        parallel_for(size, 16, |y_start, y_end| {
            let np = norm_ptr as *mut u32;
            for y in y_start..y_end {
                let y_up = if power_of_two {
                    y.wrapping_sub(1) & mask
                } else {
                    (y + size - 1) % size
                };
                let y_dn = if power_of_two { (y + 1) & mask } else { (y + 1) % size };
                let row = y * size;
                let row_up = y_up * size;
                let row_dn = y_dn * size;
                for x in 0..size {
                    let x_l = if power_of_two {
                        x.wrapping_sub(1) & mask
                    } else {
                        (x + size - 1) % size
                    };
                    let x_r = if power_of_two { (x + 1) & mask } else { (x + 1) % size };
                    let dx = (height[row + x_r] - height[row + x_l]) * NORMAL_STRENGTH;
                    let dy = (height[row_dn + x] - height[row_up + x]) * NORMAL_STRENGTH;
                    let inv_len = 1.0 / (dx * dx + dy * dy + 1.0).sqrt();
                    let nx = -dx * inv_len * MASK_BIAS + MASK_BIAS;
                    let ny = -dy * inv_len * MASK_BIAS + MASK_BIAS;
                    let nz = inv_len * MASK_BIAS + MASK_BIAS;
                    unsafe {
                        *np.add(row + x) = pack_rgb(nx, ny, nz);
                    }
                }
            }
        });
    }

    let mut flags = 0u32;
    if has_emissive.load(Ordering::Relaxed) {
        flags |= DITTOMAT_FLAG_HAS_EMISSIVE;
    }
    if has_normal {
        flags |= DITTOMAT_FLAG_HAS_NORMAL;
    }
    if has_openpbr.load(Ordering::Relaxed) {
        flags |= DITTOMAT_FLAG_HAS_OPENPBR;
    }
    flags
}

#[inline(always)]
fn blend_scalar(dst: f32, src: f32, mode: u32, alpha: f32) -> f32 {
    let blended = match mode {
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

#[inline(always)]
fn sample_layer_mask(layer: &DittoMatEvalLayer, u: f32, v: f32) -> f32 {
    if layer.mask_kind == 0 {
        return 1.0;
    }
    let sc = layer.scale.max(1.0).round_ties_even();
    let p = (sc as i32).max(1);
    let raw = match layer.mask_kind {
        1 => fbm(u * sc, v * sc, p) * WEAR_COARSE_W + value_noise(u * sc * 2.0, v * sc * 2.0, p * 2) * WEAR_FINE_W,
        2 => 1.0 - fbm(u * sc, v * sc, p),
        3 => value_noise(u * sc, v * sc, p),
        4 => v,
        _ => 1.0,
    };
    let centered = (raw - (1.0 - layer.mask_balance)) * (1.0 + layer.mask_contrast * MASK_CONTRAST_GAIN) + MASK_BIAS;
    let clamped = centered.clamp(0.0, 1.0);
    if layer.mask_invert != 0 {
        1.0 - clamped
    } else {
        clamped
    }
}

#[inline(always)]
fn sample_pattern(layer: &DittoMatEvalLayer, u: f32, v: f32) -> f32 {
    if matches!(layer.kind, 0 | 1 | 2) {
        return 1.0;
    }
    let sc = layer.scale.max(1.0).round_ties_even();
    let p = (sc as i32).max(1);
    match layer.generator {
        0 => 1.0,
        1 => value_noise(u * sc, v * sc, p),
        2 => fbm(u * sc, v * sc, p),
        3 => voronoi(u * sc, v * sc, p),
        4 => {
            let n = value_noise(u * sc, v * sc, p) * WEAR_COARSE_W
                + value_noise(u * sc * 2.0, v * sc * 2.0, p * 2) * WEAR_FINE_W;
            ((n - WEAR_LOW) / (WEAR_HIGH - WEAR_LOW)).clamp(0.0, 1.0)
        }
        5 => (1.0 - fbm(u * sc, v * sc, p) * DIRT_GAIN).clamp(0.0, 1.0),
        6 => {
            let wp = (p / 2).max(1);
            let warp = value_noise(u * (wp as f32), v * (wp as f32), wp) * STRIPE_WARP_AMP;
            MASK_BIAS + MASK_BIAS * ((u * sc + warp) * TWO_PI).sin()
        }
        7 => bricks(u * sc, v * sc),
        8 => {
            let cx = (u * sc).floor() as i32;
            let cy = (v * sc).floor() as i32;
            if ((cx + cy) & 1) == 0 { 1.0 } else { 0.0 }
        }
        _ => 1.0,
    }
}

#[inline(always)]
fn fbm(x: f32, y: f32, period: i32) -> f32 {
    let mut sum = 0.0f32;
    let mut amp = 0.5f32;
    let mut freq = 1.0f32;
    let mut p = period;
    for _ in 0..FBM_OCTAVES {
        sum += value_noise(x * freq, y * freq, p) * amp;
        freq *= 2.0;
        p *= 2;
        amp *= MASK_BIAS;
    }
    sum.clamp(0.0, 1.0)
}

#[inline(always)]
fn voronoi(x: f32, y: f32, period: i32) -> f32 {
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let mut min_dist = 2.0f32;
    for dy in -1..=1 {
        for dx in -1..=1 {
            let cx = ix + dx;
            let cy = iy + dy;
            let wx = wrap_mod(cx, period) as f32;
            let wy = wrap_mod(cy, period) as f32;
            let px = (cx as f32) + hash2(wx, wy);
            let py = (cy as f32) + hash2(wx + VORONOI_OFF_X, wy + VORONOI_OFF_Y);
            let d = ((x - px) as f64).hypot((y - py) as f64) as f32;
            if d < min_dist {
                min_dist = d;
            }
        }
    }
    (1.0 - min_dist).clamp(0.0, 1.0)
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
