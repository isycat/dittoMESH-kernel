//! Persistent incremental Substance Designer `MaterialGraph` evaluator & ARGB packer (`mat_graph_runner.rs`).
//!
//! Maps flat `#[repr(C)]` node descriptors (`0..=52`) to `MaterialGraph` nodes. Every node's result is
//! kept by a hash of its settings and everything upstream of it, so an edit only evaluates the changed
//! node and its descendants, also after adding, removing or reordering nodes, or undoing an edit.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::material_graph::{
    GraphGradientKind, GraphMathOp, GraphNodeOp, LayerBlendMode, MaterialGraph, MeshMapKind,
    NodeId, PixelOp, ShapeKind, SlopeBlurMode, Tex2D, VoronoiMode, WeaveOutput, WeavePattern,
    eval_height_to_normal, linear_to_srgb_sqrt_lut, linear_to_srgb_with_lut,
};
use crate::pool::parallel_for;

pub const MAT_GRAPH_FLAG_HAS_EMISSIVE: i32 = 1 << 0;
pub const MAT_GRAPH_FLAG_HAS_NORMAL: i32 = 1 << 1;
/// Returned when the caller cancelled the evaluation. The output buffers are unchanged.
pub const MAT_GRAPH_CANCELLED: i32 = -2;

/// Textures of graphs that are not on screen now are dropped, oldest first, beyond this many bytes.
const TEXTURE_BUDGET: usize = 256 << 20;

const KIND_FUNCTION: u32 = 50;
const KIND_MESH_MAP: u32 = 52;

/// What a graph evaluation reads besides the node descriptors.
#[derive(Default)]
pub struct MatGraphSources<'a> {
    /// The encoded programs of all function nodes. Each node holds the start and length of its own.
    pub programs: &'a [f32],
    pub mesh_maps: HashMap<MeshMapKind, Tex2D>,
    /// Zero-copy borrowed mesh maps (`(width, height, rgba_pixels)`), materialized into `Tex2D` only on cache miss.
    pub borrowed_mesh_maps: HashMap<MeshMapKind, (u32, u32, &'a [[f32; 4]])>,
}

/// Flat C-compatible descriptor for one Substance Designer node in a `.dittomat` procedural graph (72 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MatGraphNodeDesc {
    pub kind: u32,
    pub inputs: [i32; 5],
    pub params: [f32; 12],
}

impl Default for MatGraphNodeDesc {
    fn default() -> Self {
        Self {
            kind: 0,
            inputs: [-1; 5],
            params: [0.0; 12],
        }
    }
}

/// Telemetry counters proving incremental per-node DAG reuse on live edits.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct MatGraphEvalStats {
    pub cache_hits: u64,
    pub nodes_evaluated: u64,
    pub nodes_reused: u64,
    pub packs_computed: u64,
}

fn finite(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

fn valid_in(idx: i32, node_count: usize) -> Option<NodeId> {
    if idx >= 0 && (idx as usize) < node_count {
        Some(idx as usize)
    } else {
        None
    }
}

/// An input that is not connected reads the black node that the runner adds after the caller's nodes.
fn req_in(idx: i32, node_count: usize) -> NodeId {
    valid_in(idx, node_count).unwrap_or(node_count)
}

pub fn mesh_map_kind(code: f32) -> MeshMapKind {
    match code.round() as i32 {
        1 => MeshMapKind::Curvature,
        2 => MeshMapKind::WorldNormal,
        3 => MeshMapKind::TangentNormal,
        4 => MeshMapKind::Position,
        5 => MeshMapKind::Thickness,
        6 => MeshMapKind::BentNormal,
        7 => MeshMapKind::IdMap,
        8 => MeshMapKind::Height,
        _ => MeshMapKind::AmbientOcclusion,
    }
}

/// The part of `programs` that belongs to a function node; empty when the range is invalid.
fn function_program<'a>(desc: &MatGraphNodeDesc, programs: &'a [f32]) -> &'a [f32] {
    let start = finite(desc.params[0], 0.0).max(0.0) as usize;
    let len = finite(desc.params[1], 0.0).max(0.0) as usize;
    start.checked_add(len).and_then(|end| programs.get(start..end)).unwrap_or(&[])
}

/// Decodes a program: an operation code, followed by its operands. Stops at the first unknown code.
fn decode_program(code: &[f32]) -> Vec<PixelOp> {
    let mut ops = Vec::new();
    let mut words = code.iter().copied();
    while let Some(word) = words.next() {
        ops.push(match word as i32 {
            0 => PixelOp::PushU,
            1 => PixelOp::PushV,
            2 => PixelOp::PushConst(finite(words.next().unwrap_or(0.0), 0.0)),
            3 => PixelOp::SampleInput {
                input_idx: words.next().unwrap_or(0.0).max(0.0) as usize,
                channel: words.next().unwrap_or(0.0).clamp(0.0, 3.0) as u8,
            },
            4 => PixelOp::Add,
            5 => PixelOp::Sub,
            6 => PixelOp::Mul,
            7 => PixelOp::Div,
            8 => PixelOp::Min,
            9 => PixelOp::Max,
            10 => PixelOp::Sin,
            11 => PixelOp::Cos,
            12 => PixelOp::Abs,
            13 => PixelOp::Sqrt,
            14 => PixelOp::Pow,
            15 => PixelOp::Clamp01,
            16 => PixelOp::Lerp,
            17 => PixelOp::Floor,
            18 => PixelOp::Fract,
            19 => PixelOp::Step,
            20 => PixelOp::Exp,
            _ => break,
        });
    }
    ops
}

/// A 128-bit FNV-1a hash, wide enough to identify a node's result by everything it depends on.
#[derive(Clone, Copy)]
struct ContentHash(u128);

impl ContentHash {
    fn new() -> Self {
        Self(0x6c62_272e_07bb_0142_62b8_2175_6295_c58d)
    }

    fn word(&mut self, word: u32) {
        self.0 = (self.0 ^ u128::from(word)).wrapping_mul(0x0000_0000_0100_0000_0000_0000_0000_013b);
    }

    fn word64(&mut self, word: u64) {
        self.0 = (self.0 ^ u128::from(word)).wrapping_mul(0x0000_0000_0100_0000_0000_0000_0000_013b);
    }

    fn floats(&mut self, values: &[f32]) {
        self.word(values.len() as u32);
        values.iter().for_each(|v| self.word(v.to_bits()));
    }

    fn key(&mut self, key: u128) {
        for part in 0..4 {
            self.word((key >> (part * 32)) as u32);
        }
    }
}

/// Identifies each node's result by its settings, inputs and sources. Nodes in or behind a cycle have none.
struct NodeKeys<'a> {
    size: u32,
    descs: &'a [MatGraphNodeDesc],
    sources: &'a MatGraphSources<'a>,
    map_keys: HashMap<MeshMapKind, u128>,
    keys: Vec<Option<Option<u128>>>,
    visiting: Vec<bool>,
}

impl<'a> NodeKeys<'a> {
    fn compute(size: u32, descs: &'a [MatGraphNodeDesc], sources: &'a MatGraphSources<'a>) -> Vec<Option<u128>> {
        let mut keys = Self {
            size,
            descs,
            sources,
            map_keys: HashMap::new(),
            keys: vec![None; descs.len()],
            visiting: vec![false; descs.len()],
        };
        (0..descs.len()).map(|id| keys.key(id)).collect()
    }

    fn key(&mut self, id: usize) -> Option<u128> {
        if let Some(known) = self.keys[id] {
            return known;
        }
        if self.visiting[id] {
            return None;
        }
        self.visiting[id] = true;
        let key = self.hash(id);
        self.visiting[id] = false;
        self.keys[id] = Some(key);
        key
    }

    fn hash(&mut self, id: usize) -> Option<u128> {
        let desc = self.descs[id];
        let mut hash = ContentHash::new();
        hash.word(self.size);
        hash.word(desc.kind);
        if desc.kind == KIND_FUNCTION {
            hash.floats(function_program(&desc, self.sources.programs));
        } else {
            hash.floats(&desc.params);
        }
        if desc.kind == KIND_MESH_MAP {
            hash.key(self.map_key(mesh_map_kind(desc.params[0])));
        }
        for input in desc.inputs {
            match valid_in(input, self.descs.len()) {
                Some(input) => hash.key(self.key(input)?),
                None => hash.word(u32::MAX),
            }
        }
        Some(hash.0)
    }

    fn map_key(&mut self, kind: MeshMapKind) -> u128 {
        let borrowed = self.sources.borrowed_mesh_maps.get(&kind).copied();
        let owned = self.sources.mesh_maps.get(&kind);
        *self.map_keys.entry(kind).or_insert_with(|| {
            let mut hash = ContentHash::new();
            let slice: Option<(u32, &[[f32; 4]])> = borrowed
                .map(|(w, _, data)| (w, data))
                .or_else(|| owned.map(|m| (m.width, m.data.as_slice())));
            if let Some((width, data)) = slice {
                hash.word(width);
                hash.word(data.len() as u32);
                const CHUNK_PIXELS: usize = 16_384;
                if data.len() <= CHUNK_PIXELS {
                    for p in data {
                        let lo = u64::from(p[0].to_bits()) | (u64::from(p[1].to_bits()) << 32);
                        let hi = u64::from(p[2].to_bits()) | (u64::from(p[3].to_bits()) << 32);
                        hash.word64(lo);
                        hash.word64(hi);
                    }
                } else {
                    let n_chunks = data.len().div_ceil(CHUNK_PIXELS);
                    let mut chunk_hashes = vec![0u128; n_chunks];
                    let out_p = chunk_hashes.as_mut_ptr() as usize;
                    parallel_for(n_chunks, 1, |beg, end| unsafe {
                        let out = out_p as *mut u128;
                        for ci in beg..end {
                            let start = ci * CHUNK_PIXELS;
                            let stop = (start + CHUNK_PIXELS).min(data.len());
                            let mut h = ContentHash::new();
                            for p in &data[start..stop] {
                                let lo = u64::from(p[0].to_bits()) | (u64::from(p[1].to_bits()) << 32);
                                let hi = u64::from(p[2].to_bits()) | (u64::from(p[3].to_bits()) << 32);
                                h.word64(lo);
                                h.word64(hi);
                            }
                            *out.add(ci) = h.0;
                        }
                    });
                    for ck in chunk_hashes {
                        hash.key(ck);
                    }
                }
            }
            hash.0
        })
    }
}

struct StoredTexture {
    texture: Arc<Tex2D>,
    last_used: u64,
}

/// Node textures by content, so undo, reordering and switching between materials find earlier results.
#[derive(Default)]
struct TextureStore {
    textures: HashMap<u128, StoredTexture>,
    total_bytes: usize,
    clock: u64,
}

impl TextureStore {
    #[inline]
    fn texture_bytes(texture: &Tex2D) -> usize {
        texture.data.len() * size_of::<[f32; 4]>()
    }

    fn get(&mut self, key: u128) -> Option<Arc<Tex2D>> {
        let stored = self.textures.get_mut(&key)?;
        stored.last_used = self.clock;
        Some(Arc::clone(&stored.texture))
    }

    fn put(&mut self, key: u128, texture: &Arc<Tex2D>) {
        let added = Self::texture_bytes(texture);
        if let Some(prev) = self.textures.insert(key, StoredTexture { texture: Arc::clone(texture), last_used: self.clock }) {
            self.total_bytes = self.total_bytes.saturating_sub(Self::texture_bytes(&prev.texture));
        }
        self.total_bytes += added;
    }

    fn trim(&mut self, keys: &[Option<u128>]) {
        if self.total_bytes <= TEXTURE_BUDGET {
            return;
        }
        let in_use: HashSet<u128> = keys.iter().flatten().copied().collect();
        let mut idle: Vec<(u64, u128, usize)> = self
            .textures
            .iter()
            .filter(|(key, _)| !in_use.contains(key))
            .map(|(key, stored)| (stored.last_used, *key, Self::texture_bytes(&stored.texture)))
            .collect();
        idle.sort_unstable();
        for (_, key, size) in idle {
            if self.total_bytes <= TEXTURE_BUDGET {
                break;
            }
            if self.textures.remove(&key).is_some() {
                self.total_bytes = self.total_bytes.saturating_sub(size);
            }
        }
    }
}

fn build_subgraph_preset(preset: u32, scale: u32, seed: u32) -> MaterialGraph {
    let mut g = MaterialGraph::new("SubGraph");
    let s = scale.clamp(1, 32);
    match preset {
        1 => {
            // Scratched metal sub-graph: anisotropic scratches + FBM grunge blend + normal
            let scr = g.add_node(
                "Scratches",
                GraphNodeOp::Scratches {
                    count: (s * 24).clamp(16, 400),
                    length_min: 0.08,
                    length_max: 0.35,
                    width: 0.004,
                    angle_rad: 0.0,
                    angle_spread: 0.35,
                    seed,
                },
            );
            let fbm = g.add_node(
                "Grunge",
                GraphNodeOp::FbmNoise { scale: s, octaves: 4, persistence: 0.5, ridged: false, seed: seed.wrapping_add(11) },
            );
            let blend = g.add_node(
                "Blend",
                GraphNodeOp::Blend { base: fbm, top: scr, mask: None, mode: LayerBlendMode::Screen, opacity: 0.65 },
            );
            let nrm = g.add_node("Normal", GraphNodeOp::HeightToNormal { input: blend, strength: 2.0 });
            g.out_base_color = Some(blend);
            g.out_height = Some(blend);
            g.out_roughness = Some(blend);
            g.out_normal = Some(nrm);
        }
        2 => {
            // Cracked terrain sub-graph: Voronoi edge distance + directional warp + bevel
            let vor = g.add_node(
                "Voronoi",
                GraphNodeOp::Voronoi { scale: s.max(2), jitter: 0.85, mode: VoronoiMode::EdgeDistance, seed },
            );
            let warp_n = g.add_node("WarpNoise", GraphNodeOp::PerlinNoise { scale: (s * 2).min(32), seed: seed.wrapping_add(7) });
            let warped = g.add_node("Warp", GraphNodeOp::Warp { input: vor, gradient: warp_n, intensity: 0.06 });
            let scan = g.add_node("Cracks", GraphNodeOp::HistogramScan { input: warped, position: 0.14, contrast: 0.85 });
            let nrm = g.add_node("Normal", GraphNodeOp::HeightToNormal { input: scan, strength: 3.0 });
            g.out_base_color = Some(scan);
            g.out_height = Some(scan);
            g.out_normal = Some(nrm);
        }
        _ => {
            // Brick/stone tile sub-graph: TileGenerator + FloodFill random grayscale + AoFromHeight
            let tiles = g.add_node(
                "Tiles",
                GraphNodeOp::TileGenerator {
                    cols: s.max(2),
                    rows: (s * 2).clamp(2, 32),
                    offset_row: 0.5,
                    gap_x: 0.05,
                    gap_y: 0.05,
                    bevel: 0.12,
                    luminance_random: 0.3,
                    slope_random: 0.15,
                    seed,
                },
            );
            let ff = g.add_node("FloodFill", GraphNodeOp::FloodFill { input: tiles, threshold: 0.25 });
            let ffr = g.add_node("RandomTone", GraphNodeOp::FloodFillToRandomGrayscale { flood_fill: ff, seed });
            let ao = g.add_node("AO", GraphNodeOp::AoFromHeight { input: tiles, radius: 6.0, intensity: 1.5 });
            let nrm = g.add_node("Normal", GraphNodeOp::HeightToNormal { input: tiles, strength: 2.5 });
            g.out_base_color = Some(ffr);
            g.out_height = Some(tiles);
            g.out_ao = Some(ao);
            g.out_normal = Some(nrm);
        }
    }
    g
}

fn build_curve_lut(y0: f32, y1: f32, y2: f32, y3: f32) -> [f32; 64] {
    let mut lut = [0.0f32; 64];
    for (i, slot) in lut.iter_mut().enumerate() {
        let t = i as f32 / 63.0;
        let u = 1.0 - t;
        // Cubic Bernstein curve through 4 user-controlled curve points.
        let v = u * u * u * y0 + 3.0 * u * u * t * y1 + 3.0 * u * t * t * y2 + t * t * t * y3;
        *slot = v.clamp(0.0, 1.0);
    }
    lut
}

fn build_node_op(desc: &MatGraphNodeDesc, node_count: usize, programs: &[f32]) -> GraphNodeOp {
    let p = desc.params;
    let ins = desc.inputs;
    match desc.kind {
        0 => GraphNodeOp::UniformColor {
            color: [
                finite(p[0], 0.5).clamp(0.0, 1.0),
                finite(p[1], 0.5).clamp(0.0, 1.0),
                finite(p[2], 0.5).clamp(0.0, 1.0),
                finite(p[3], 1.0).clamp(0.0, 1.0),
            ],
        },
        1 => GraphNodeOp::PerlinNoise {
            scale: (finite(p[0], 6.0).round() as i32).clamp(1, 64) as u32,
            seed: finite(p[1], 1.0).max(0.0).round() as u32,
        },
        2 => GraphNodeOp::FbmNoise {
            scale: (finite(p[0], 6.0).round() as i32).clamp(1, 64) as u32,
            octaves: (finite(p[1], 4.0).round() as i32).clamp(1, 8) as u32,
            persistence: finite(p[2], 0.5).clamp(0.1, 0.95),
            ridged: finite(p[3], 0.0) >= 0.5,
            seed: finite(p[4], 1.0).max(0.0).round() as u32,
        },
        3 => {
            let mode = match (finite(p[2], 0.0).round() as i32).clamp(0, 3) {
                1 => VoronoiMode::F2,
                2 => VoronoiMode::EdgeDistance,
                3 => VoronoiMode::CellId,
                _ => VoronoiMode::F1,
            };
            GraphNodeOp::Voronoi {
                scale: (finite(p[0], 6.0).round() as i32).clamp(1, 64) as u32,
                jitter: finite(p[1], 0.85).clamp(0.0, 1.0),
                mode,
                seed: finite(p[3], 1.0).max(0.0).round() as u32,
            }
        }
        4 => GraphNodeOp::TileGenerator {
            cols: (finite(p[0], 4.0).round() as i32).clamp(1, 32) as u32,
            rows: (finite(p[1], 4.0).round() as i32).clamp(1, 32) as u32,
            offset_row: finite(p[2], 0.5).clamp(0.0, 1.0),
            gap_x: finite(p[3], 0.06).clamp(0.0, 0.45),
            gap_y: finite(p[4], 0.06).clamp(0.0, 0.45),
            bevel: finite(p[5], 0.1).clamp(0.0, 0.45),
            luminance_random: finite(p[6], 0.25).clamp(0.0, 1.0),
            slope_random: finite(p[7], 0.1).clamp(0.0, 1.0),
            seed: finite(p[8], 1.0).max(0.0).round() as u32,
        },
        5 => GraphNodeOp::TileSampler {
            pattern: req_in(ins[0], node_count),
            cols: (finite(p[0], 4.0).round() as i32).clamp(1, 32) as u32,
            rows: (finite(p[1], 4.0).round() as i32).clamp(1, 32) as u32,
            scale: finite(p[2], 0.9).clamp(0.1, 2.0),
            scale_random: finite(p[3], 0.15).clamp(0.0, 1.0),
            rotation_random: finite(p[4], 0.2).clamp(0.0, 1.0),
            pos_random: finite(p[5], 0.15).clamp(0.0, 1.0),
            scale_map: valid_in(ins[1], node_count),
            rotation_map: valid_in(ins[2], node_count),
            mask_map: valid_in(ins[3], node_count),
            color_map: valid_in(ins[4], node_count),
            seed: finite(p[6], 1.0).max(0.0).round() as u32,
        },
        6 => {
            let kind = match (finite(p[0], 0.0).round() as i32).clamp(0, 7) {
                1 => ShapeKind::Square,
                2 => ShapeKind::Cone,
                3 => ShapeKind::Paraboloid,
                4 => ShapeKind::Bell,
                5 => ShapeKind::Stripes,
                6 => ShapeKind::Checker,
                7 => ShapeKind::Hexagon,
                _ => ShapeKind::Disc,
            };
            GraphNodeOp::Shape {
                kind,
                scale: finite(p[1], 0.85).clamp(0.05, 2.0),
                sharpness: finite(p[2], 0.5).clamp(0.0, 1.0),
                tiling: (finite(p[3], 1.0).round() as i32).clamp(1, 16) as u32,
            }
        }
        7 => {
            let kind = match (finite(p[0], 0.0).round() as i32).clamp(0, 2) {
                1 => GraphGradientKind::Radial,
                2 => GraphGradientKind::Reflected,
                _ => GraphGradientKind::Linear,
            };
            GraphNodeOp::Gradient {
                kind,
                angle_rad: finite(p[1], 0.0).to_radians(),
                repeat: finite(p[2], 1.0).clamp(0.25, 16.0),
            }
        }
        8 => GraphNodeOp::Scratches {
            count: (finite(p[0], 80.0).round() as i32).clamp(1, 500) as u32,
            length_min: finite(p[1], 0.05).clamp(0.01, 1.0),
            length_max: finite(p[2], 0.25).clamp(0.02, 1.0),
            width: finite(p[3], 0.005).clamp(0.001, 0.08),
            angle_rad: finite(p[4], 0.0).to_radians(),
            angle_spread: finite(p[5], 30.0).to_radians(),
            seed: finite(p[6], 1.0).max(0.0).round() as u32,
        },
        9 => GraphNodeOp::Splatter {
            count: (finite(p[0], 64.0).round() as i32).clamp(1, 400) as u32,
            radius_min: finite(p[1], 0.02).clamp(0.005, 0.4),
            radius_max: finite(p[2], 0.08).clamp(0.01, 0.5),
            luminance_var: finite(p[3], 0.4).clamp(0.0, 1.0),
            seed: finite(p[4], 1.0).max(0.0).round() as u32,
        },
        10 => GraphNodeOp::FloodFill {
            input: req_in(ins[0], node_count),
            threshold: finite(p[0], 0.25).clamp(0.01, 0.99),
        },
        11 => GraphNodeOp::FloodFillToRandomGrayscale {
            flood_fill: req_in(ins[0], node_count),
            seed: finite(p[0], 7.0).max(0.0).round() as u32,
        },
        12 => GraphNodeOp::FloodFillToRandomColor {
            flood_fill: req_in(ins[0], node_count),
            seed: finite(p[0], 7.0).max(0.0).round() as u32,
        },
        13 => GraphNodeOp::FloodFillToGradient {
            flood_fill: req_in(ins[0], node_count),
            angle_rad: finite(p[0], 0.0).to_radians(),
            angle_random: finite(p[1], 0.5).clamp(0.0, 1.0),
            seed: finite(p[2], 7.0).max(0.0).round() as u32,
        },
        14 => GraphNodeOp::FloodFillToBBoxSize { flood_fill: req_in(ins[0], node_count) },
        15 => GraphNodeOp::FloodFillToPosition { flood_fill: req_in(ins[0], node_count) },
        16 => GraphNodeOp::Blend {
            base: req_in(ins[0], node_count),
            top: req_in(ins[1], node_count),
            mask: valid_in(ins[2], node_count),
            mode: LayerBlendMode::from_u32((finite(p[0], 0.0).round() as i32).clamp(0, 23) as u32),
            opacity: finite(p[1], 1.0).clamp(0.0, 1.0),
        },
        17 => GraphNodeOp::Levels {
            input: req_in(ins[0], node_count),
            in_low: finite(p[0], 0.0).clamp(0.0, 0.98),
            in_mid: finite(p[1], 0.5).clamp(0.05, 4.0),
            in_high: finite(p[2], 1.0).clamp(0.02, 1.0),
            out_low: finite(p[3], 0.0).clamp(0.0, 1.0),
            out_high: finite(p[4], 1.0).clamp(0.0, 1.0),
        },
        18 => GraphNodeOp::AutoLevels { input: req_in(ins[0], node_count) },
        19 => GraphNodeOp::HistogramScan {
            input: req_in(ins[0], node_count),
            position: finite(p[0], 0.5).clamp(0.0, 1.0),
            contrast: finite(p[1], 0.5).clamp(0.0, 1.0),
        },
        20 => GraphNodeOp::HistogramRange {
            input: req_in(ins[0], node_count),
            range: finite(p[0], 0.5).clamp(0.0, 1.0),
            position: finite(p[1], 0.5).clamp(0.0, 1.0),
        },
        21 => GraphNodeOp::Curve {
            input: req_in(ins[0], node_count),
            lut: build_curve_lut(
                finite(p[0], 0.0),
                finite(p[1], 0.25),
                finite(p[2], 0.75),
                finite(p[3], 1.0),
            ),
        },
        22 => GraphNodeOp::ColorToMask {
            input: req_in(ins[0], node_count),
            target_rgb: [
                finite(p[0], 0.5).clamp(0.0, 1.0),
                finite(p[1], 0.5).clamp(0.0, 1.0),
                finite(p[2], 0.5).clamp(0.0, 1.0),
            ],
            range: finite(p[3], 0.25).clamp(0.01, 1.5),
            softness: finite(p[4], 0.1).clamp(0.0, 1.0),
        },
        23 => {
            let mid_pos = finite(p[9], 0.5).clamp(0.05, 0.95);
            GraphNodeOp::GradientMap {
                input: req_in(ins[0], node_count),
                stops: vec![
                    (0.0, [finite(p[0], 0.12).clamp(0.0, 1.0), finite(p[1], 0.10).clamp(0.0, 1.0), finite(p[2], 0.09).clamp(0.0, 1.0), 1.0]),
                    (mid_pos, [finite(p[3], 0.48).clamp(0.0, 1.0), finite(p[4], 0.42).clamp(0.0, 1.0), finite(p[5], 0.36).clamp(0.0, 1.0), 1.0]),
                    (1.0, [finite(p[6], 0.85).clamp(0.0, 1.0), finite(p[7], 0.80).clamp(0.0, 1.0), finite(p[8], 0.72).clamp(0.0, 1.0), 1.0]),
                ],
            }
        }
        24 => GraphNodeOp::Hsl {
            input: req_in(ins[0], node_count),
            hue_shift: finite(p[0], 0.0).clamp(-1.0, 1.0),
            saturation: finite(p[1], 0.0).clamp(-1.0, 1.0),
            lightness: finite(p[2], 0.0).clamp(-1.0, 1.0),
        },
        25 => GraphNodeOp::Invert { input: req_in(ins[0], node_count) },
        26 => GraphNodeOp::Sharpen {
            input: req_in(ins[0], node_count),
            intensity: finite(p[0], 0.5).clamp(0.0, 4.0),
        },
        27 => GraphNodeOp::Quantize {
            input: req_in(ins[0], node_count),
            steps: (finite(p[0], 6.0).round() as i32).clamp(2, 64) as u32,
        },
        28 => {
            let op = match (finite(p[0], 2.0).round() as i32).clamp(0, 7) {
                0 => GraphMathOp::Add,
                1 => GraphMathOp::Subtract,
                3 => GraphMathOp::Divide,
                4 => GraphMathOp::Power,
                5 => GraphMathOp::Min,
                6 => GraphMathOp::Max,
                7 => GraphMathOp::Clamp01,
                _ => GraphMathOp::Multiply,
            };
            GraphNodeOp::MathOp {
                a: req_in(ins[0], node_count),
                b: valid_in(ins[1], node_count),
                op,
                scalar: finite(p[1], 1.0).clamp(-10.0, 10.0),
            }
        }
        29 => GraphNodeOp::Blur {
            input: req_in(ins[0], node_count),
            radius: finite(p[0], 2.0).clamp(0.0, 32.0),
        },
        30 => GraphNodeOp::DirectionalBlur {
            input: req_in(ins[0], node_count),
            length: finite(p[0], 6.0).clamp(0.0, 48.0),
            angle_rad: finite(p[1], 0.0).to_radians(),
        },
        31 => GraphNodeOp::NonUniformBlur {
            input: req_in(ins[0], node_count),
            intensity_map: req_in(ins[1], node_count),
            max_radius: finite(p[0], 6.0).clamp(0.0, 24.0),
        },
        32 => {
            let mode = match (finite(p[2], 0.0).round() as i32).clamp(0, 2) {
                1 => SlopeBlurMode::Min,
                2 => SlopeBlurMode::Max,
                _ => SlopeBlurMode::Blur,
            };
            GraphNodeOp::SlopeBlur {
                input: req_in(ins[0], node_count),
                slope: req_in(ins[1], node_count),
                intensity: finite(p[0], 0.15).clamp(0.0, 2.0),
                samples: (finite(p[1], 8.0).round() as i32).clamp(1, 32) as u32,
                mode,
            }
        }
        33 => GraphNodeOp::Warp {
            input: req_in(ins[0], node_count),
            gradient: req_in(ins[1], node_count),
            intensity: finite(p[0], 0.08).clamp(-1.0, 1.0),
        },
        34 => GraphNodeOp::DirectionalWarp {
            input: req_in(ins[0], node_count),
            intensity_map: req_in(ins[1], node_count),
            intensity: finite(p[0], 0.08).clamp(-1.0, 1.0),
            angle_rad: finite(p[1], 0.0).to_radians(),
        },
        35 => {
            let mode = match (finite(p[2], 0.0).round() as i32).clamp(0, 2) {
                1 => SlopeBlurMode::Min,
                2 => SlopeBlurMode::Max,
                _ => SlopeBlurMode::Blur,
            };
            GraphNodeOp::MultiDirectionalWarp {
                input: req_in(ins[0], node_count),
                intensity_map: req_in(ins[1], node_count),
                intensity: finite(p[0], 0.08).clamp(0.0, 1.0),
                directions: (finite(p[1], 4.0).round() as i32).clamp(2, 8) as u32,
                mode,
            }
        }
        36 => GraphNodeOp::Transform2D {
            input: req_in(ins[0], node_count),
            scale: [finite(p[0], 1.0).clamp(0.1, 16.0), finite(p[1], 1.0).clamp(0.1, 16.0)],
            rotate_rad: finite(p[2], 0.0).to_radians(),
            offset: [finite(p[3], 0.0), finite(p[4], 0.0)],
        },
        37 => GraphNodeOp::Distance {
            mask: req_in(ins[0], node_count),
            source: valid_in(ins[1], node_count),
            max_distance: finite(p[0], 0.25).clamp(0.01, 2.0),
            combine_source: finite(p[1], 0.0) >= 0.5,
        },
        38 => GraphNodeOp::EdgeDetect {
            input: req_in(ins[0], node_count),
            edge_width: finite(p[0], 1.5).clamp(0.25, 16.0),
            roundness: finite(p[1], 0.2).clamp(0.0, 1.0),
            invert: finite(p[2], 0.0) >= 0.5,
        },
        39 => GraphNodeOp::Bevel {
            input: req_in(ins[0], node_count),
            distance: finite(p[0], 0.08).clamp(0.005, 0.5),
            smooth: finite(p[1], 0.2).clamp(0.0, 1.0),
        },
        40 => GraphNodeOp::HeightToNormal {
            input: req_in(ins[0], node_count),
            strength: finite(p[0], 2.5).clamp(0.0, 16.0),
        },
        41 => GraphNodeOp::CurvatureFromNormal {
            input: req_in(ins[0], node_count),
            intensity: finite(p[0], 1.5).clamp(0.0, 8.0),
        },
        42 => GraphNodeOp::AoFromHeight {
            input: req_in(ins[0], node_count),
            radius: finite(p[0], 6.0).clamp(1.0, 24.0),
            intensity: finite(p[1], 1.2).clamp(0.0, 4.0),
        },
        43 => GraphNodeOp::ChannelSplit {
            input: req_in(ins[0], node_count),
            channel: (finite(p[0], 0.0).round() as i32).clamp(0, 3) as u8,
        },
        44 => GraphNodeOp::RgbaMerge {
            r: req_in(ins[0], node_count),
            g: req_in(ins[1], node_count),
            b: req_in(ins[2], node_count),
            a: valid_in(ins[3], node_count),
        },
        45 => {
            let preset = (finite(p[0], 0.0).round() as i32).clamp(0, 2) as u32;
            let scale = (finite(p[1], 4.0).round() as i32).clamp(1, 32) as u32;
            let seed = finite(p[2], 1.0).max(0.0).round() as u32;
            let ch = (finite(p[3], 0.0).round() as i32).clamp(0, 6) as u8;
            GraphNodeOp::SubGraph {
                graph: Box::new(build_subgraph_preset(preset, scale, seed)),
                output_channel: ch,
            }
        }
        46 => GraphNodeOp::Weave {
            pattern: match finite(p[0], 0.0).round() as i32 {
                1 => WeavePattern::Basket,
                2 => WeavePattern::Twill,
                3 => WeavePattern::Satin,
                _ => WeavePattern::Plain,
            },
            columns: (finite(p[1], 24.0).round() as i32).clamp(2, 256) as u32,
            rows: (finite(p[2], 24.0).round() as i32).clamp(2, 256) as u32,
            gap: finite(p[3], 0.08).clamp(0.0, 0.9),
            roundness: finite(p[4], 0.8).clamp(0.0, 1.0),
            fibers: finite(p[5], 0.3).clamp(0.0, 1.0),
            output: match finite(p[6], 0.0).round() as i32 {
                1 => WeaveOutput::LengthwiseMask,
                2 => WeaveOutput::ThreadTone,
                _ => WeaveOutput::Height,
            },
            seed: finite(p[7], 1.0).max(0.0).round() as u32,
        },
        47 => GraphNodeOp::WoodGrain {
            rings: (finite(p[0], 10.0).round() as i32).clamp(1, 64) as u32,
            waviness: finite(p[1], 0.4).clamp(0.0, 1.0),
            knots: (finite(p[2], 1.0).round() as i32).clamp(0, 16) as u32,
            knot_size: finite(p[3], 0.08).clamp(0.01, 0.4),
            fibers: finite(p[4], 0.5).clamp(0.0, 1.0),
            seed: finite(p[5], 1.0).max(0.0).round() as u32,
        },
        48 => GraphNodeOp::HistogramSelect {
            input: req_in(ins[0], node_count),
            position: finite(p[0], 0.5).clamp(0.0, 1.0),
            range: finite(p[1], 0.25).clamp(0.0, 1.0),
            contrast: finite(p[2], 0.5).clamp(0.0, 1.0),
        },
        49 => GraphNodeOp::HeightBlend {
            base: req_in(ins[0], node_count),
            top: req_in(ins[1], node_count),
            base_height: req_in(ins[2], node_count),
            top_height: req_in(ins[3], node_count),
            balance: finite(p[0], 0.5).clamp(0.0, 1.0),
            contrast: finite(p[1], 0.8).clamp(0.0, 1.0),
            mask_only: finite(p[2], 0.0) >= 0.5,
        },
        KIND_FUNCTION => GraphNodeOp::PixelProcessor {
            inputs: ins.iter().map(|&input| req_in(input, node_count)).collect(),
            program: decode_program(function_program(desc, programs)),
        },
        51 => GraphNodeOp::NormalCombine {
            base: req_in(ins[0], node_count),
            detail: req_in(ins[1], node_count),
            opacity: finite(p[0], 1.0).clamp(0.0, 1.0),
        },
        KIND_MESH_MAP => GraphNodeOp::MeshMapInput { map_kind: mesh_map_kind(p[0]) },
        _ => GraphNodeOp::UniformColor { color: [0.5, 0.5, 0.5, 1.0] },
    }
}

#[inline]
fn u8_norm(v: f32) -> u32 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u32
}

/// The height that is level with the surface.
const LEVEL_HEIGHT: u32 = 128;

#[derive(Clone, Copy)]
struct PackMask {
    base: bool,
    aorm: bool,
    emissive: bool,
    normal: bool,
}

fn ensure_len_for_pack(buf: &mut Vec<u32>, len: usize, src_len: usize) {
    if src_len >= len {
        buf.clear();
        buf.reserve(len);
        // SAFETY: `u32` is Copy and `pack_pbr_to_argb` writes every index `0..len` when `src_len >= len`.
        unsafe { buf.set_len(len) };
    } else {
        buf.resize(len, 0);
    }
}

struct PackInputs<'a> {
    base: Option<&'a [[f32; 4]]>,
    ao: Option<&'a [[f32; 4]]>,
    roughness: Option<&'a [[f32; 4]]>,
    metallic: Option<&'a [[f32; 4]]>,
    height: Option<&'a [[f32; 4]]>,
    emissive: Option<&'a [[f32; 4]]>,
    normal: Option<&'a [[f32; 4]]>,
}

fn pack_pbr_to_argb(
    px: usize,
    inputs: &PackInputs<'_>,
    pack: PackMask,
    out_base: &mut [u32],
    out_aorm: &mut [u32],
    out_emissive: &mut [u32],
    out_normal: &mut [u32],
) {
    let srgb_lut = linear_to_srgb_sqrt_lut();
    let base_len = if pack.base {
        inputs.base.map_or(px, |d| d.len()).min(out_base.len()).min(px)
    } else {
        0
    };
    let aorm_len = if pack.aorm {
        [inputs.ao, inputs.roughness, inputs.metallic, inputs.height]
            .into_iter()
            .flatten()
            .map(<[[f32; 4]]>::len)
            .min()
            .unwrap_or(px)
            .min(out_aorm.len())
            .min(px)
    } else {
        0
    };
    let em_len = if pack.emissive {
        inputs.emissive.map_or(px, |d| d.len()).min(out_emissive.len()).min(px)
    } else {
        0
    };
    let nm_len = if pack.normal {
        inputs.normal.map_or(px, |d| d.len()).min(out_normal.len()).min(px)
    } else {
        0
    };
    let n = base_len.max(aorm_len).max(em_len).max(nm_len);
    if n == 0 {
        return;
    }

    let bp = out_base.as_mut_ptr() as usize;
    let ap = out_aorm.as_mut_ptr() as usize;
    let ep = out_emissive.as_mut_ptr() as usize;
    let np = out_normal.as_mut_ptr() as usize;
    let def_gray = u8_norm(linear_to_srgb_with_lut(0.5, srgb_lut));
    let def_base = 0xFF00_0000 | (def_gray << 16) | (def_gray << 8) | def_gray;
    let def_aorm = (LEVEL_HEIGHT << 24) | (255 << 16) | (128 << 8);
    let def_normal = 0xFF80_80FFu32;

    parallel_for(n, 4096, |i0, i1| unsafe {
        if i0 < base_len {
            let db = bp as *mut u32;
            let b1 = i1.min(base_len);
            if let Some(bc) = inputs.base {
                for i in i0..b1 {
                    let c = bc[i];
                    let r = u8_norm(linear_to_srgb_with_lut(c[0], srgb_lut));
                    let g = u8_norm(linear_to_srgb_with_lut(c[1], srgb_lut));
                    let b = u8_norm(linear_to_srgb_with_lut(c[2], srgb_lut));
                    *db.add(i) = 0xFF00_0000 | (r << 16) | (g << 8) | b;
                }
            } else {
                std::slice::from_raw_parts_mut(db.add(i0), b1 - i0).fill(def_base);
            }
        }
        if i0 < aorm_len {
            let da = ap as *mut u32;
            let a1 = i1.min(aorm_len);
            match (inputs.ao, inputs.roughness, inputs.metallic, inputs.height) {
                (None, None, None, None) => {
                    std::slice::from_raw_parts_mut(da.add(i0), a1 - i0).fill(def_aorm);
                }
                (Some(ao), Some(rg), Some(mt), Some(ht)) => {
                    for i in i0..a1 {
                        let aov = u8_norm(ao[i][0]);
                        let rgv = u8_norm(rg[i][0]);
                        let mtv = u8_norm(mt[i][0]);
                        let htv = u8_norm(ht[i][0]);
                        *da.add(i) = (htv << 24) | (aov << 16) | (rgv << 8) | mtv;
                    }
                }
                (Some(ao), Some(rg), Some(mt), None) => {
                    let h_bits = LEVEL_HEIGHT << 24;
                    for i in i0..a1 {
                        let aov = u8_norm(ao[i][0]);
                        let rgv = u8_norm(rg[i][0]);
                        let mtv = u8_norm(mt[i][0]);
                        *da.add(i) = h_bits | (aov << 16) | (rgv << 8) | mtv;
                    }
                }
                (ao, rg, mt, ht) => {
                    for i in i0..a1 {
                        let aov = ao.map_or(255, |d| u8_norm(d[i][0]));
                        let rgv = rg.map_or(128, |d| u8_norm(d[i][0]));
                        let mtv = mt.map_or(0, |d| u8_norm(d[i][0]));
                        let htv = ht.map_or(LEVEL_HEIGHT, |d| u8_norm(d[i][0]));
                        *da.add(i) = (htv << 24) | (aov << 16) | (rgv << 8) | mtv;
                    }
                }
            }
        }
        if i0 < em_len {
            let de = ep as *mut u32;
            let e1 = i1.min(em_len);
            if let Some(em) = inputs.emissive {
                for i in i0..e1 {
                    let e = em[i];
                    let er = u8_norm(linear_to_srgb_with_lut(e[0], srgb_lut));
                    let eg = u8_norm(linear_to_srgb_with_lut(e[1], srgb_lut));
                    let eb = u8_norm(linear_to_srgb_with_lut(e[2], srgb_lut));
                    *de.add(i) = 0xFF00_0000 | (er << 16) | (eg << 8) | eb;
                }
            } else {
                std::slice::from_raw_parts_mut(de.add(i0), e1 - i0).fill(0xFF00_0000);
            }
        }
        if i0 < nm_len {
            let dn = np as *mut u32;
            let n1 = i1.min(nm_len);
            if let Some(nm) = inputs.normal {
                for i in i0..n1 {
                    let v = nm[i];
                    let nx = u8_norm(v[0]);
                    let ny = u8_norm(v[1]);
                    let nz = u8_norm(v[2]);
                    *dn.add(i) = 0xFF00_0000 | (nx << 16) | (ny << 8) | nz;
                }
            } else {
                std::slice::from_raw_parts_mut(dn.add(i0), n1 - i0).fill(def_normal);
            }
        }
    });
}

#[derive(Default)]
pub struct MaterialGraphRunner {
    store: TextureStore,
    /// The contents behind each output in the packed images below.
    packed_outputs: Option<[Option<u128>; 7]>,
    cached_flags: i32,
    cached_base: Vec<u32>,
    cached_aorm: Vec<u32>,
    cached_emissive: Vec<u32>,
    cached_normal: Vec<u32>,
    stats: MatGraphEvalStats,
}

impl MaterialGraphRunner {
    pub fn stats(&self) -> MatGraphEvalStats {
        self.stats
    }

    pub fn reset_stats(&mut self) {
        self.stats = MatGraphEvalStats::default();
    }

    pub fn clear_cache(&mut self) {
        self.store = TextureStore::default();
        self.packed_outputs = None;
        self.cached_base.clear();
        self.cached_aorm.clear();
        self.cached_emissive.clear();
        self.cached_normal.clear();
    }

    fn count_reachable(graph: &MaterialGraph, outputs: &[Option<NodeId>]) -> usize {
        let mut seen = vec![false; graph.nodes.len()];
        let mut stack: Vec<NodeId> = outputs.iter().flatten().copied().collect();
        while let Some(id) = stack.pop() {
            if id >= seen.len() || seen[id] {
                continue;
            }
            seen[id] = true;
            for inp in graph.nodes[id].inputs() {
                if inp < seen.len() && !seen[inp] {
                    stack.push(inp);
                }
            }
        }
        seen.into_iter().filter(|&b| b).count()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn eval_sync(
        &mut self,
        size: u32,
        descs: &[MatGraphNodeDesc],
        outputs_7: [i32; 7],
        out_base: &mut [u32],
        out_aorm: &mut [u32],
        out_emissive: &mut [u32],
        out_normal: &mut [u32],
    ) -> i32 {
        let sources = MatGraphSources::default();
        self.eval(size, descs, &sources, outputs_7, &|| false, out_base, out_aorm, out_emissive, out_normal)
    }

    /// Evaluates the nodes behind `outputs_7` that no earlier evaluation has already computed. Asks `stop`
    /// before each node, and returns [`MAT_GRAPH_CANCELLED`] once it is true.
    #[allow(clippy::too_many_arguments)]
    pub fn eval(
        &mut self,
        size: u32,
        descs: &[MatGraphNodeDesc],
        sources: &MatGraphSources,
        outputs_7: [i32; 7],
        stop: &dyn Fn() -> bool,
        out_base: &mut [u32],
        out_aorm: &mut [u32],
        out_emissive: &mut [u32],
        out_normal: &mut [u32],
    ) -> i32 {
        let px = (size as usize) * (size as usize);
        let n = descs.len();
        let keys = NodeKeys::compute(size, descs, sources);
        let _background = (size > crate::pool::BACKGROUND_EDGE).then(crate::pool::background);
        // An output without a key is behind a cycle, so its content cannot be compared.
        let comparable = outputs_7.iter().all(|&out| valid_in(out, n).is_none_or(|id| keys[id].is_some()));
        let output_keys = outputs_7.map(|out| valid_in(out, n).and_then(|id| keys[id]));

        if comparable && self.packed_outputs == Some(output_keys) && self.cached_base.len() == px {
            self.stats.cache_hits += 1;
            self.copy_packed(px, out_base, out_aorm, out_emissive, out_normal);
            return self.cached_flags;
        }

        self.store.clock += 1;
        let mut graph = MaterialGraph::new("DittoMatGraph");
        for desc in descs {
            graph.add_node("", build_node_op(desc, n, sources.programs));
        }
        graph.add_node("Unconnected", GraphNodeOp::UniformColor { color: [0.0, 0.0, 0.0, 1.0] });
        let mut uncached_mesh_maps: Option<HashMap<MeshMapKind, Tex2D>> = None;
        for (id, key) in keys.iter().enumerate() {
            if let Some(texture) = key.and_then(|key| self.store.get(key)) {
                graph.supply_texture(id, size, size, texture);
            } else if descs[id].kind == KIND_MESH_MAP && !sources.borrowed_mesh_maps.is_empty() {
                let kind = mesh_map_kind(descs[id].params[0]);
                if let Some(&(width, height, data)) = sources.borrowed_mesh_maps.get(&kind) {
                    uncached_mesh_maps
                        .get_or_insert_with(HashMap::new)
                        .entry(kind)
                        .or_insert_with(|| Tex2D { width, height, data: data.to_vec() });
                }
            }
        }

        let map_out = |idx: i32| valid_in(idx, n);
        graph.out_base_color = map_out(outputs_7[0]);
        graph.out_metallic = map_out(outputs_7[1]);
        graph.out_roughness = map_out(outputs_7[2]);
        graph.out_height = map_out(outputs_7[3]);
        graph.out_normal = map_out(outputs_7[4]);
        graph.out_ao = map_out(outputs_7[5]);
        graph.out_emissive = map_out(outputs_7[6]);

        let reachable = Self::count_reachable(&graph, &outputs_7.map(map_out));
        let eval_maps = uncached_mesh_maps.as_ref().unwrap_or(&sources.mesh_maps);
        let (completed, executed) = graph.evaluate_outputs_until(size, size, eval_maps, &HashMap::new(), stop);
        for (id, key) in keys.iter().enumerate() {
            if let (Some(key), Some(texture)) = (*key, graph.cached_texture(id)) {
                self.store.put(key, texture);
            }
        }
        self.store.trim(&keys);
        self.stats.nodes_evaluated += executed as u64;
        if !completed {
            return MAT_GRAPH_CANCELLED;
        }
        self.stats.nodes_reused += reachable.saturating_sub(executed) as u64;
        self.stats.packs_computed += 1;

        let has_emissive = graph.out_emissive.is_some();
        let has_normal = graph.out_normal.is_some() || graph.out_height.is_some();
        let mut flags = 0i32;
        if has_emissive {
            flags |= MAT_GRAPH_FLAG_HAS_EMISSIVE;
        }
        if has_normal {
            flags |= MAT_GRAPH_FLAG_HAS_NORMAL;
        }

        let prev = if comparable && self.cached_base.len() == px { self.packed_outputs } else { None };
        let prev_had_emissive = (self.cached_flags & MAT_GRAPH_FLAG_HAS_EMISSIVE) != 0 && self.cached_emissive.len() == px;
        let prev_had_normal = (self.cached_flags & MAT_GRAPH_FLAG_HAS_NORMAL) != 0 && self.cached_normal.len() == px;
        let pack = PackMask {
            base: prev.is_none_or(|p| p[0] != output_keys[0]),
            aorm: prev.is_none_or(|p| {
                p[1] != output_keys[1] || p[2] != output_keys[2] || p[3] != output_keys[3] || p[5] != output_keys[5]
            }),
            emissive: has_emissive && prev.is_none_or(|p| !prev_had_emissive || p[6] != output_keys[6]),
            normal: has_normal
                && prev.is_none_or(|p| {
                    !prev_had_normal || p[4] != output_keys[4] || (output_keys[4].is_none() && p[3] != output_keys[3])
                }),
        };

        let cached_tex = |slot: Option<NodeId>| slot.and_then(|id| graph.cached_texture(id)).map(Arc::as_ref);
        let base_tex = if pack.base { cached_tex(graph.out_base_color) } else { None };
        let ao_tex = if pack.aorm { cached_tex(graph.out_ao) } else { None };
        let rough_tex = if pack.aorm { cached_tex(graph.out_roughness) } else { None };
        let metal_tex = if pack.aorm { cached_tex(graph.out_metallic) } else { None };
        let height_tex = if pack.aorm || (pack.normal && graph.out_normal.is_none()) {
            cached_tex(graph.out_height)
        } else {
            None
        };
        let emissive_tex = if pack.emissive { cached_tex(graph.out_emissive) } else { None };
        let explicit_normal = if pack.normal { cached_tex(graph.out_normal) } else { None };
        let derived_normal = if pack.normal && explicit_normal.is_none() {
            height_tex.map(|h| eval_height_to_normal(h, 2.0))
        } else {
            None
        };
        let normal_tex = explicit_normal.or(derived_normal.as_ref());

        if pack.base {
            ensure_len_for_pack(&mut self.cached_base, px, base_tex.map_or(px, |t| t.data.len()));
        }
        if pack.aorm {
            let aorm_src = [ao_tex, rough_tex, metal_tex, height_tex.filter(|_| graph.out_height.is_some())]
                .into_iter()
                .flatten()
                .map(|t| t.data.len())
                .min()
                .unwrap_or(px);
            ensure_len_for_pack(&mut self.cached_aorm, px, aorm_src);
        }
        if has_emissive {
            if pack.emissive {
                ensure_len_for_pack(&mut self.cached_emissive, px, emissive_tex.map_or(px, |t| t.data.len()));
            }
        } else {
            self.cached_emissive.clear();
        }
        if has_normal {
            if pack.normal {
                ensure_len_for_pack(&mut self.cached_normal, px, normal_tex.map_or(px, |t| t.data.len()));
            }
        } else {
            self.cached_normal.clear();
        }

        if pack.base || pack.aorm || pack.emissive || pack.normal {
            let inputs = PackInputs {
                base: base_tex.map(|t| t.data.as_slice()),
                ao: ao_tex.map(|t| t.data.as_slice()),
                roughness: rough_tex.map(|t| t.data.as_slice()),
                metallic: metal_tex.map(|t| t.data.as_slice()),
                height: if graph.out_height.is_some() { height_tex.map(|t| t.data.as_slice()) } else { None },
                emissive: emissive_tex.map(|t| t.data.as_slice()),
                normal: normal_tex.map(|t| t.data.as_slice()),
            };
            pack_pbr_to_argb(
                px,
                &inputs,
                pack,
                &mut self.cached_base,
                &mut self.cached_aorm,
                &mut self.cached_emissive,
                &mut self.cached_normal,
            );
        }

        self.packed_outputs = comparable.then_some(output_keys);
        self.cached_flags = flags;
        self.copy_packed(px, out_base, out_aorm, out_emissive, out_normal);
        flags
    }

    fn copy_packed(&self, px: usize, base: &mut [u32], aorm: &mut [u32], emissive: &mut [u32], normal: &mut [u32]) {
        let do_aorm = aorm.len() >= px;
        let do_emissive = (self.cached_flags & MAT_GRAPH_FLAG_HAS_EMISSIVE) != 0 && emissive.len() >= px;
        let do_normal = (self.cached_flags & MAT_GRAPH_FLAG_HAS_NORMAL) != 0 && normal.len() >= px;
        if px >= 262_144 {
            let b_dst = base.as_mut_ptr() as usize;
            let a_dst = if do_aorm { aorm.as_mut_ptr() as usize } else { 0 };
            let e_dst = if do_emissive { emissive.as_mut_ptr() as usize } else { 0 };
            let n_dst = if do_normal { normal.as_mut_ptr() as usize } else { 0 };
            let b_src = &self.cached_base;
            let a_src = &self.cached_aorm;
            let e_src = &self.cached_emissive;
            let n_src = &self.cached_normal;
            crate::pool::parallel_for(px, 65_536, |start, end| {
                let len = end - start;
                // SAFETY: each chunk `[start..end)` is disjoint and within `px`.
                unsafe {
                    std::ptr::copy_nonoverlapping(b_src.as_ptr().add(start), (b_dst as *mut u32).add(start), len);
                    if a_dst != 0 {
                        std::ptr::copy_nonoverlapping(a_src.as_ptr().add(start), (a_dst as *mut u32).add(start), len);
                    }
                    if e_dst != 0 {
                        std::ptr::copy_nonoverlapping(e_src.as_ptr().add(start), (e_dst as *mut u32).add(start), len);
                    }
                    if n_dst != 0 {
                        std::ptr::copy_nonoverlapping(n_src.as_ptr().add(start), (n_dst as *mut u32).add(start), len);
                    }
                }
            });
            return;
        }
        base[..px].copy_from_slice(&self.cached_base);
        if do_aorm {
            aorm[..px].copy_from_slice(&self.cached_aorm);
        }
        if do_emissive {
            emissive[..px].copy_from_slice(&self.cached_emissive);
        }
        if do_normal {
            normal[..px].copy_from_slice(&self.cached_normal);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incremental_dag_reuses_upstream_generators_on_downstream_edit() {
        let mut runner = MaterialGraphRunner::default();
        let mut descs = vec![
            // 0: TileGenerator
            MatGraphNodeDesc {
                kind: 4,
                inputs: [-1; 5],
                params: [4.0, 4.0, 0.5, 0.06, 0.06, 0.1, 0.25, 0.1, 1.0, 0.0, 0.0, 0.0],
            },
            // 1: FloodFill(0)
            MatGraphNodeDesc {
                kind: 10,
                inputs: [0, -1, -1, -1, -1],
                params: [0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            },
            // 2: FloodFillToRandomGrayscale(1)
            MatGraphNodeDesc {
                kind: 11,
                inputs: [1, -1, -1, -1, -1],
                params: [7.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            },
            // 3: GradientMap(2)
            MatGraphNodeDesc {
                kind: 23,
                inputs: [2, -1, -1, -1, -1],
                params: [0.15, 0.12, 0.10, 0.48, 0.42, 0.36, 0.82, 0.76, 0.68, 0.5, 0.0, 0.0],
            },
            // 4: HeightToNormal(0)
            MatGraphNodeDesc {
                kind: 40,
                inputs: [0, -1, -1, -1, -1],
                params: [2.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            },
            // 5: AoFromHeight(0)
            MatGraphNodeDesc {
                kind: 42,
                inputs: [0, -1, -1, -1, -1],
                params: [4.0, 1.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            },
        ];
        let outputs = [3, -1, -1, 0, 4, 5, -1];
        let sz = 64u32;
        let px = (sz * sz) as usize;
        let mut base = vec![0u32; px];
        let mut aorm = vec![0u32; px];
        let mut em = vec![0u32; px];
        let mut nrm = vec![0u32; px];

        // Cold run evaluates all 6 nodes.
        let flags1 = runner.eval_sync(sz, &descs, outputs, &mut base, &mut aorm, &mut em, &mut nrm);
        assert_eq!(flags1, MAT_GRAPH_FLAG_HAS_NORMAL);
        assert_eq!(runner.stats().nodes_evaluated, 6);
        assert_eq!(runner.stats().nodes_reused, 0);

        // Identical re-eval hits full cache (0 nodes evaluated!).
        runner.reset_stats();
        runner.eval_sync(sz, &descs, outputs, &mut base, &mut aorm, &mut em, &mut nrm);
        assert_eq!(runner.stats().cache_hits, 1);
        assert_eq!(runner.stats().nodes_evaluated, 0);

        // Editing downstream HeightToNormal strength ONLY re-evaluates node 4 (reuses all 5 other nodes!).
        runner.reset_stats();
        descs[4].params[0] = 5.0;
        runner.eval_sync(sz, &descs, outputs, &mut base, &mut aorm, &mut em, &mut nrm);
        assert_eq!(runner.stats().nodes_evaluated, 1, "Only edited downstream HeightToNormal should re-evaluate");
        assert_eq!(runner.stats().nodes_reused, 5, "All 5 upstream/sibling nodes must be reused from DAG cache");

        // Partial output repacking must match a cold evaluation bit-for-bit across all maps.
        let mut cold = MaterialGraphRunner::default();
        let (mut cbase, mut caorm, mut cem, mut cnrm) = (vec![0u32; px], vec![0u32; px], vec![0u32; px], vec![0u32; px]);
        cold.eval_sync(sz, &descs, outputs, &mut cbase, &mut caorm, &mut cem, &mut cnrm);
        assert_eq!(base, cbase);
        assert_eq!(aorm, caorm);
        assert_eq!(nrm, cnrm);
    }

    #[test]
    fn every_node_kind_evaluates_cleanly() {
        let mut runner = MaterialGraphRunner::default();
        let mut descs = Vec::new();
        // Node 0: UniformColor, Node 1: Perlin, Node 2: TileGenerator (good binary mask for FloodFill/Distance/EdgeDetect)
        descs.push(MatGraphNodeDesc { kind: 0, inputs: [-1; 5], params: [0.6, 0.4, 0.3, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] });
        descs.push(MatGraphNodeDesc { kind: 1, inputs: [-1; 5], params: [4.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] });
        descs.push(MatGraphNodeDesc { kind: 4, inputs: [-1; 5], params: [3.0, 3.0, 0.5, 0.08, 0.08, 0.08, 0.2, 0.1, 2.0, 0.0, 0.0, 0.0] });
        descs.push(MatGraphNodeDesc { kind: 10, inputs: [2, -1, -1, -1, -1], params: [0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] });
        descs.push(MatGraphNodeDesc { kind: 40, inputs: [2, -1, -1, -1, -1], params: [2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] });
        for kind in 0..=KIND_MESH_MAP {
            let in0 = match kind {
                11..=15 => 3, // FloodFill consumer
                41 => 4,      // CurvatureFromNormal consumer
                _ => 2,
            };
            let d = MatGraphNodeDesc {
                kind,
                inputs: [in0, 1, 0, -1, -1],
                params: [2.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0],
            };
            descs.push(d);
            let target = (descs.len() - 1) as i32;
            let mut base = vec![0u32; 16 * 16];
            let mut aorm = vec![0u32; 16 * 16];
            let mut em = vec![0u32; 16 * 16];
            let mut nrm = vec![0u32; 16 * 16];
            let flags = runner.eval_sync(16, &descs, [target, -1, -1, -1, -1, -1, -1], &mut base, &mut aorm, &mut em, &mut nrm);
            assert!(flags >= 0, "Node kind {kind} failed evaluation");
            assert!(base.iter().all(|&px| (px >> 24) == 0xFF), "Node kind {kind} produced invalid alpha");
        }
    }

    #[test]
    fn a_graph_hands_on_its_height_and_is_level_without_one() {
        let grey = node(0, &[], &[0.25, 0.25, 0.25, 1.0]);
        let height_of = |outputs| {
            let (mut base, mut aorm) = (vec![0u32; 16 * 16], vec![0u32; 16 * 16]);
            MaterialGraphRunner::default().eval_sync(16, &[grey], outputs, &mut base, &mut aorm, &mut [], &mut []);
            aorm[0] >> 24
        };
        assert_eq!(height_of([0, -1, -1, 0, -1, -1, -1]), 64);
        assert_eq!(height_of([0, -1, -1, -1, -1, -1, -1]), LEVEL_HEIGHT);
    }

    const SIZE: u32 = 64;

    fn node(kind: u32, inputs: &[i32], params: &[f32]) -> MatGraphNodeDesc {
        let mut desc = MatGraphNodeDesc { kind, ..Default::default() };
        desc.inputs[..inputs.len()].copy_from_slice(inputs);
        desc.params[..params.len()].copy_from_slice(params);
        desc
    }

    fn eval(runner: &mut MaterialGraphRunner, descs: &[MatGraphNodeDesc], sources: &MatGraphSources, output: i32) -> Vec<u32> {
        let mut base = vec![0u32; (SIZE * SIZE) as usize];
        let outputs = [output, -1, -1, -1, -1, -1, -1];
        let flags = runner.eval(SIZE, descs, sources, outputs, &|| false, &mut base, &mut [], &mut [], &mut []);
        assert!(flags >= 0);
        base
    }

    /// Linear gray levels of the first channel.
    fn gray(kind: u32, params: &[f32]) -> Vec<f32> {
        let mut graph = MaterialGraph::new("test");
        let id = graph.add_node("node", build_node_op(&node(kind, &[], params), 0, &[]));
        graph.eval_node(id, SIZE, SIZE, &HashMap::new(), &HashMap::new()).0.data.iter().map(|p| p[0]).collect()
    }

    #[test]
    fn adding_removing_and_undoing_only_evaluates_what_is_new() {
        let mut runner = MaterialGraphRunner::default();
        let sources = MatGraphSources::default();
        let noise = node(1, &[], &[4.0, 1.0]);
        let blur = |radius| node(29, &[0], &[radius]);
        let first = eval(&mut runner, &[noise, blur(2.0)], &sources, 1);
        runner.reset_stats();

        eval(&mut runner, &[noise, blur(2.0), node(25, &[1], &[])], &sources, 2);
        assert_eq!(runner.stats().nodes_evaluated, 1, "A new node must not evaluate the others again");
        eval(&mut runner, &[noise, blur(5.0)], &sources, 1);
        assert_eq!(runner.stats().nodes_evaluated, 2);
        let undone = eval(&mut runner, &[noise, blur(2.0)], &sources, 1);
        assert_eq!(runner.stats().nodes_evaluated, 2, "Undo must find the earlier result");
        assert_eq!(first, undone);
        let reordered = eval(&mut runner, &[node(29, &[1], &[2.0]), noise], &sources, 0);
        assert_eq!(runner.stats().nodes_evaluated, 2);
        assert_eq!(first, reordered);
    }

    #[test]
    fn cancelling_leaves_the_output_alone_and_keeps_finished_nodes() {
        let mut runner = MaterialGraphRunner::default();
        let descs = [node(1, &[], &[4.0, 1.0]), node(29, &[0], &[2.0])];
        let asked = std::cell::Cell::new(0);
        let stop = || {
            asked.set(asked.get() + 1);
            asked.get() > 1
        };
        let mut base = vec![7u32; (SIZE * SIZE) as usize];
        let sources = MatGraphSources::default();
        let outputs = [1, -1, -1, -1, -1, -1, -1];
        let result = runner.eval(SIZE, &descs, &sources, outputs, &stop, &mut base, &mut [], &mut [], &mut []);
        assert_eq!(result, MAT_GRAPH_CANCELLED);
        assert!(base.iter().all(|&px| px == 7));
        runner.reset_stats();
        let finished = eval(&mut runner, &descs, &sources, 1);
        assert_eq!(runner.stats().nodes_evaluated, 1);
        assert_eq!(finished, eval(&mut MaterialGraphRunner::default(), &descs, &sources, 1));
    }

    #[test]
    fn unconnected_inputs_are_black_and_cycles_end() {
        let mut runner = MaterialGraphRunner::default();
        let sources = MatGraphSources::default();
        let white = node(0, &[], &[1.0; 4]);
        let inverted = eval(&mut runner, &[white, node(25, &[-1], &[])], &sources, 1);
        assert!(inverted.iter().all(|&px| px == 0xFFFF_FFFF), "Must invert black, not the first node");
        eval(&mut runner, &[node(25, &[1], &[]), node(25, &[0], &[])], &sources, 0);
    }

    #[test]
    fn functions_read_their_own_program_and_notice_edits() {
        let mut runner = MaterialGraphRunner::default();
        let descs = [node(0, &[], &[0.25; 4]), node(KIND_FUNCTION, &[0], &[1.0, 8.0])];
        // One word that belongs to nobody, then sample(input 0) * k.
        let program = |k: f32| [99.0, 0.0, 1.0, 3.0, 0.0, 0.0, 2.0, k, 6.0];
        let mut run = |code: &[f32]| eval(&mut runner, &descs, &MatGraphSources { programs: code, ..Default::default() }, 1)[0];
        assert_eq!(run(&program(4.0)), 0xFFFF_FFFF);
        assert_eq!(run(&program(0.0)), 0xFF00_0000);
        assert_eq!(run(&program(4.0)[..8]), 0xFF00_0000, "A range past the end has no program");
    }

    #[test]
    fn mesh_maps_reach_their_nodes_and_updates_reevaluate() {
        let mut runner = MaterialGraphRunner::default();
        let descs = [node(KIND_MESH_MAP, &[], &[1.0]), node(25, &[0], &[]), node(1, &[], &[4.0])];
        let with = |v: f32| MatGraphSources {
            mesh_maps: HashMap::from([(MeshMapKind::Curvature, Tex2D::new_gray(8, 8, v))]),
            ..Default::default()
        };
        assert_eq!(eval(&mut runner, &descs, &with(0.0), 1)[0], 0xFFFF_FFFF);
        assert_eq!(eval(&mut runner, &descs, &with(1.0), 1)[0], 0xFF00_0000);
        runner.reset_stats();
        eval(&mut runner, &descs, &with(0.0), 1);
        assert_eq!(runner.stats().nodes_evaluated, 0);
    }

    #[test]
    fn height_blend_covers_fully_at_both_ends() {
        for (balance, expected) in [(0.0, 0.0), (1.0, 1.0)] {
            let heights = [Tex2D::new_gray(4, 4, 1.0 - expected), Tex2D::new_gray(4, 4, expected)];
            let against = [&heights[1], &heights[0]];
            let mask = crate::material_graph::eval_height_blend([&heights[0], &heights[1]], against, balance, 0.5, true);
            assert!(mask.data.iter().all(|p| p[0] == expected));
        }
    }

    #[test]
    fn height_edit_with_explicit_normal_matches_cold_eval() {
        let mut warm = MaterialGraphRunner::default();
        let sources = MatGraphSources::default();
        let px = (SIZE * SIZE) as usize;
        let run = |runner: &mut MaterialGraphRunner, h: f32| {
            let descs = [
                node(0, &[], &[0.5, 0.5, 0.5, 1.0]),
                node(0, &[], &[h, h, h, 1.0]),
                node(0, &[], &[0.5, 0.5, 1.0, 1.0]),
            ];
            let outputs = [0, -1, -1, 1, 2, -1, -1];
            let (mut base, mut aorm, mut em, mut nrm) =
                (vec![0u32; px], vec![0u32; px], vec![0u32; px], vec![0u32; px]);
            let flags = runner.eval(SIZE, &descs, &sources, outputs, &|| false, &mut base, &mut aorm, &mut em, &mut nrm);
            assert!(flags >= 0);
            (flags, base, aorm, nrm)
        };
        let _ = run(&mut warm, 0.25);
        let after_warm = run(&mut warm, 0.75);
        let after_cold = run(&mut MaterialGraphRunner::default(), 0.75);
        assert_eq!(after_warm, after_cold);
    }

    /// The step across each border must look like the steps between neighbors inside the image.
    #[test]
    fn generators_tile_without_a_seam() {
        let n = SIZE as usize;
        let cases: [(u32, &[f32]); 17] = [
            (1, &[6.0, 1.0]),
            (2, &[4.0, 4.0, 0.5, 0.0, 1.0]),
            (2, &[4.0, 4.0, 0.5, 1.0, 1.0]),
            (3, &[5.0, 0.85, 0.0, 1.0]),
            (3, &[5.0, 0.85, 2.0, 1.0]),
            (4, &[4.0, 4.0, 0.5, 0.1, 0.1, 0.3, 0.2, 0.1, 1.0]),
            (6, &[1.0, 0.8, 0.5, 2.0]),
            (8, &[60.0, 0.1, 0.3, 0.03, 20.0, 25.0, 1.0]),
            (9, &[40.0, 0.05, 0.1, 0.4, 1.0]),
            (46, &[0.0, 7.0, 7.0, 0.1, 0.8, 0.0, 0.0, 1.0]),
            (46, &[1.0, 6.0, 6.0, 0.1, 0.8, 0.0, 0.0, 1.0]),
            (46, &[2.0, 6.0, 6.0, 0.1, 0.8, 0.0, 0.0, 1.0]),
            (46, &[3.0, 6.0, 6.0, 0.1, 0.8, 0.0, 0.0, 1.0]),
            (47, &[4.0, 0.4, 0.0, 0.1, 0.0, 1.0]),
            (47, &[4.0, 1.0, 3.0, 0.15, 0.0, 5.0]),
            (47, &[4.0, 0.0, 1.0, 0.1, 0.0, 9.0]),
            (0, &[0.3; 4]),
        ];
        for (kind, params) in cases {
            let image = gray(kind, params);
            let step = |along_u: bool, i: usize| -> f32 {
                let at = |a: usize, b: usize| if along_u { image[b * n + a] } else { image[a * n + b] };
                (0..n).map(|b| (at((i + 1) % n, b) - at(i, b)).abs()).sum::<f32>() / n as f32
            };
            for along_u in [true, false] {
                let inside = (0..n - 1).map(|i| step(along_u, i)).fold(0.0f32, f32::max);
                let border = step(along_u, n - 1);
                assert!(border <= inside * 1.05 + 1e-3, "kind {kind} {params:?}: border {border}, inside {inside}");
            }
            assert!(image.iter().all(|v| (0.0..=1.0).contains(v)));
        }
    }
}
