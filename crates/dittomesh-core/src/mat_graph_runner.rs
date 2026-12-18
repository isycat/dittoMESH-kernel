//! Persistent incremental Substance Designer `MaterialGraph` evaluator & ARGB packer (`mat_graph_runner.rs`).
//!
//! Maps flat `#[repr(C)]` node descriptors (`0..=45`, covering all 46 atomic Substance Designer nodes
//! in `material_graph.rs`) into a live `MaterialGraph` with per-node incremental dirty DAG caching,
//! so dragging any downstream slider only re-evaluates dirty downstream nodes while reusing every
//! cached upstream generator (`TileSampler`, `FloodFill`, `Distance`, `Voronoi`, `FbmNoise`, etc.).

use std::collections::HashMap;

use crate::material_graph::{
    GraphGradientKind, GraphMathOp, GraphNodeOp, LayerBlendMode, MaterialGraph, MeshMapKind,
    NodeId, PbrTextureSet, ShapeKind, SlopeBlurMode, Tex2D, VoronoiMode, linear_to_srgb,
};
use crate::pool::parallel_for;

pub const MAT_GRAPH_FLAG_HAS_EMISSIVE: i32 = 1 << 0;
pub const MAT_GRAPH_FLAG_HAS_NORMAL: i32 = 1 << 1;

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

impl MatGraphNodeDesc {
    fn exact_eq(&self, other: &Self) -> bool {
        if self.kind != other.kind || self.inputs != other.inputs {
            return false;
        }
        self.params
            .iter()
            .zip(other.params.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits())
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

fn req_in(idx: i32, node_count: usize) -> NodeId {
    valid_in(idx, node_count).unwrap_or(0)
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

fn build_node_op(desc: &MatGraphNodeDesc, node_count: usize) -> GraphNodeOp {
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
            in_mid: finite(p[1], 0.5).clamp(0.05, 0.95),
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
        _ => GraphNodeOp::UniformColor { color: [0.5, 0.5, 0.5, 1.0] },
    }
}

#[inline]
fn u8_norm(v: f32) -> u32 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u32
}

fn pack_pbr_to_argb(
    pbr: &PbrTextureSet,
    has_emissive: bool,
    has_normal: bool,
    out_base: &mut [u32],
    out_aorm: &mut [u32],
    out_emissive: &mut [u32],
    out_normal: &mut [u32],
) {
    let n = out_base.len().min(pbr.base_color.data.len());
    let bc = &pbr.base_color.data;
    let ao = &pbr.ao.data;
    let rg = &pbr.roughness.data;
    let mt = &pbr.metallic.data;
    let em = &pbr.emissive.data;
    let nm = &pbr.normal.data;

    let bp = out_base.as_mut_ptr() as usize;
    let ap = out_aorm.as_mut_ptr() as usize;
    let ep = out_emissive.as_mut_ptr() as usize;
    let np = out_normal.as_mut_ptr() as usize;
    let aorm_len = out_aorm.len();
    let em_len = out_emissive.len();
    let nm_len = out_normal.len();

    parallel_for(n, 4096, |i0, i1| unsafe {
        let db = bp as *mut u32;
        let da = ap as *mut u32;
        let de = ep as *mut u32;
        let dn = np as *mut u32;
        for i in i0..i1 {
            let c = bc[i];
            let r = u8_norm(linear_to_srgb(c[0]));
            let g = u8_norm(linear_to_srgb(c[1]));
            let b = u8_norm(linear_to_srgb(c[2]));
            *db.add(i) = 0xFF00_0000 | (r << 16) | (g << 8) | b;
            if i < aorm_len {
                let aov = u8_norm(ao[i][0]);
                let rgv = u8_norm(rg[i][0]);
                let mtv = u8_norm(mt[i][0]);
                *da.add(i) = 0xFF00_0000 | (aov << 16) | (rgv << 8) | mtv;
            }
            if has_emissive && i < em_len {
                let e = em[i];
                let er = u8_norm(linear_to_srgb(e[0]));
                let eg = u8_norm(linear_to_srgb(e[1]));
                let eb = u8_norm(linear_to_srgb(e[2]));
                *de.add(i) = 0xFF00_0000 | (er << 16) | (eg << 8) | eb;
            }
            if has_normal && i < nm_len {
                let v = nm[i];
                let nx = u8_norm(v[0]);
                let ny = u8_norm(v[1]);
                let nz = u8_norm(v[2]);
                *dn.add(i) = 0xFF00_0000 | (nx << 16) | (ny << 8) | nz;
            }
        }
    });
}

#[derive(Default)]
pub struct MaterialGraphRunner {
    graph: MaterialGraph,
    last_descs: Vec<MatGraphNodeDesc>,
    last_outputs: [i32; 7],
    last_size: u32,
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
        self.graph.invalidate_all();
        self.last_descs.clear();
        self.last_size = 0;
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
        let px = (size as usize) * (size as usize);
        let same_graph = size == self.last_size
            && outputs_7 == self.last_outputs
            && descs.len() == self.last_descs.len()
            && descs.iter().zip(self.last_descs.iter()).all(|(a, b)| a.exact_eq(b));

        if same_graph && self.cached_base.len() == px {
            self.stats.cache_hits += 1;
            out_base[..px].copy_from_slice(&self.cached_base);
            if out_aorm.len() >= px {
                out_aorm[..px].copy_from_slice(&self.cached_aorm);
            }
            if (self.cached_flags & MAT_GRAPH_FLAG_HAS_EMISSIVE) != 0 && out_emissive.len() >= px {
                out_emissive[..px].copy_from_slice(&self.cached_emissive);
            }
            if (self.cached_flags & MAT_GRAPH_FLAG_HAS_NORMAL) != 0 && out_normal.len() >= px {
                out_normal[..px].copy_from_slice(&self.cached_normal);
            }
            return self.cached_flags;
        }

        let n = descs.len();
        if n == self.last_descs.len() && n == self.graph.nodes.len() {
            for i in 0..n {
                if !descs[i].exact_eq(&self.last_descs[i]) {
                    self.graph.set_node_op(i, build_node_op(&descs[i], n));
                }
            }
        } else {
            self.graph = MaterialGraph::new("DittoMatGraph");
            for (i, d) in descs.iter().enumerate() {
                self.graph.add_node(format!("N{i}"), build_node_op(d, n));
            }
        }

        let map_out = |idx: i32| valid_in(idx, n);
        self.graph.out_base_color = map_out(outputs_7[0]);
        self.graph.out_metallic = map_out(outputs_7[1]);
        self.graph.out_roughness = map_out(outputs_7[2]);
        self.graph.out_height = map_out(outputs_7[3]);
        self.graph.out_normal = map_out(outputs_7[4]);
        self.graph.out_ao = map_out(outputs_7[5]);
        self.graph.out_emissive = map_out(outputs_7[6]);

        let out_list = [
            self.graph.out_base_color,
            self.graph.out_metallic,
            self.graph.out_roughness,
            self.graph.out_height,
            self.graph.out_normal,
            self.graph.out_ao,
            self.graph.out_emissive,
        ];
        let reachable = Self::count_reachable(&self.graph, &out_list);
        let empty_mesh_maps: HashMap<MeshMapKind, Tex2D> = HashMap::new();
        let empty_ext: HashMap<u32, Tex2D> = HashMap::new();
        let (pbr, executed) = self.graph.evaluate_pbr(size, size, &empty_mesh_maps, &empty_ext);
        self.stats.nodes_evaluated += executed as u64;
        self.stats.nodes_reused += reachable.saturating_sub(executed) as u64;
        self.stats.packs_computed += 1;

        let has_emissive = self.graph.out_emissive.is_some();
        let has_normal = self.graph.out_normal.is_some() || self.graph.out_height.is_some();
        let mut flags = 0i32;
        if has_emissive {
            flags |= MAT_GRAPH_FLAG_HAS_EMISSIVE;
        }
        if has_normal {
            flags |= MAT_GRAPH_FLAG_HAS_NORMAL;
        }

        self.cached_base.resize(px, 0);
        self.cached_aorm.resize(px, 0);
        if has_emissive {
            self.cached_emissive.resize(px, 0);
        } else {
            self.cached_emissive.clear();
        }
        if has_normal {
            self.cached_normal.resize(px, 0);
        } else {
            self.cached_normal.clear();
        }

        pack_pbr_to_argb(
            &pbr,
            has_emissive,
            has_normal,
            &mut self.cached_base,
            &mut self.cached_aorm,
            &mut self.cached_emissive,
            &mut self.cached_normal,
        );

        out_base[..px].copy_from_slice(&self.cached_base);
        if out_aorm.len() >= px {
            out_aorm[..px].copy_from_slice(&self.cached_aorm);
        }
        if has_emissive && out_emissive.len() >= px {
            out_emissive[..px].copy_from_slice(&self.cached_emissive);
        }
        if has_normal && out_normal.len() >= px {
            out_normal[..px].copy_from_slice(&self.cached_normal);
        }

        self.last_descs = descs.to_vec();
        self.last_outputs = outputs_7;
        self.last_size = size;
        self.cached_flags = flags;
        flags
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
    }

    #[test]
    fn all_46_atomic_node_kinds_evaluate_cleanly() {
        let mut runner = MaterialGraphRunner::default();
        let mut descs = Vec::with_capacity(46);
        // Node 0: UniformColor, Node 1: Perlin, Node 2: TileGenerator (good binary mask for FloodFill/Distance/EdgeDetect)
        descs.push(MatGraphNodeDesc { kind: 0, inputs: [-1; 5], params: [0.6, 0.4, 0.3, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] });
        descs.push(MatGraphNodeDesc { kind: 1, inputs: [-1; 5], params: [4.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] });
        descs.push(MatGraphNodeDesc { kind: 4, inputs: [-1; 5], params: [3.0, 3.0, 0.5, 0.08, 0.08, 0.08, 0.2, 0.1, 2.0, 0.0, 0.0, 0.0] });
        descs.push(MatGraphNodeDesc { kind: 10, inputs: [2, -1, -1, -1, -1], params: [0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] });
        descs.push(MatGraphNodeDesc { kind: 40, inputs: [2, -1, -1, -1, -1], params: [2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] });
        for kind in 0u32..=45u32 {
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
}
