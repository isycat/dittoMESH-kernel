//! Full Bézier/Hermite F-Curve & Non-Linear Animation (NLA) Engine (`animation.rs`).
//!
//! Zero-dependency animation evaluation system matching Blender's Graph Editor & NLA Editor:
//! - **`FCurve`**: arbitrary scalar animation channel (`"shapekey.Smile"`, `"bone.Spine.rot_x"`, etc.)
//!   with `Constant`, `Linear`, `Bezier`, `QuadEaseInOut`, `Back`, `Bounce`, `Elastic` interpolation,
//!   Blender `AutoClamped` / `Vector` / `Aligned` / `Free` handle auto-computation, monotonic
//!   `correct_bezpart` clamping, and exact Newton-Raphson + bisection cubic Bézier $x(t) = f$ solver!
//! - **`FModifier`**: `Cycles` (`Repeat`, `RepeatOffset`, `Mirror`), `Noise`, `Limits`, `Stepped`.
//! - **`NlaStack` / `NlaTrack` / `NlaStrip`**: multi-track non-linear animation layering with
//!   `Replace`, `Add`, `Subtract`, `Multiply`, `Combine` blending, smooth `blend_in` / `blend_out`
//!   envelopes, `repeat`, `scale`, `reversed`, `extrapolation` (`Hold`/`HoldForward`/`Nothing`),
//!   `solo` / `mute` track control, driving both `ShapeKeyStack` and `Skeleton` poses!

use std::collections::BTreeMap;

use crate::rigging::{
    BoneKeyframe, KeyframeInterp, RigAction, Skeleton, quat_conj, quat_identity, quat_mul,
    quat_norm, quat_slerp,
};
use crate::shapekeys::ShapeKeyStack;

// ============================================================================
// F-Curves (Bézier / Hermite / Easing + F-Modifiers)
// ============================================================================

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HandleType {
    Free = 0,
    Aligned = 1,
    Vector = 2,
    #[default]
    AutoClamped = 3,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FCurveInterp {
    Constant = 0,
    Linear = 1,
    #[default]
    Bezier = 2,
    QuadEaseInOut = 3,
    Back = 4,
    Bounce = 5,
    Elastic = 6,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CycleMode {
    #[default]
    None = 0,
    Repeat = 1,
    RepeatOffset = 2,
    Mirror = 3,
}

#[derive(Debug, Clone)]
pub enum FModifier {
    Cycles {
        before: CycleMode,
        after: CycleMode,
    },
    Noise {
        scale: f32,
        strength: f32,
        phase: f32,
        offset: f32,
    },
    Limits {
        min_y: Option<f32>,
        max_y: Option<f32>,
    },
    Stepped {
        step_size: f32,
        offset: f32,
    },
}

#[derive(Debug, Clone)]
pub struct FCurveKey {
    pub frame: f32,
    pub value: f32,
    pub handle_left: [f32; 2],
    pub handle_right: [f32; 2],
    pub handle_type: HandleType,
    pub interp: FCurveInterp,
}

impl FCurveKey {
    pub fn new(frame: f32, value: f32, interp: FCurveInterp) -> Self {
        let f = if frame.is_finite() { frame } else { 0.0 };
        let v = if value.is_finite() { value } else { 0.0 };
        Self {
            frame: f,
            value: v,
            handle_left: [f - 1.0, v],
            handle_right: [f + 1.0, v],
            handle_type: HandleType::AutoClamped,
            interp,
        }
    }

    pub fn with_handles(
        frame: f32,
        value: f32,
        handle_left: [f32; 2],
        handle_right: [f32; 2],
    ) -> Self {
        let f = if frame.is_finite() { frame } else { 0.0 };
        let v = if value.is_finite() { value } else { 0.0 };
        Self {
            frame: f,
            value: v,
            handle_left,
            handle_right,
            handle_type: HandleType::Free,
            interp: FCurveInterp::Bezier,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct FCurve {
    pub data_path: String,
    pub array_index: u32,
    pub keys: Vec<FCurveKey>,
    pub modifiers: Vec<FModifier>,
    pub muted: bool,
}

impl FCurve {
    pub fn new(data_path: impl Into<String>, array_index: u32) -> Self {
        Self {
            data_path: data_path.into(),
            array_index,
            keys: Vec::new(),
            modifiers: Vec::new(),
            muted: false,
        }
    }

    pub fn add_key(&mut self, key: FCurveKey) {
        if !key.frame.is_finite() || !key.value.is_finite() {
            return;
        }
        if let Some(existing) = self.keys.iter_mut().find(|k| (k.frame - key.frame).abs() < 1e-4) {
            *existing = key;
        } else {
            self.keys.push(key);
            self.keys.sort_by(|a, b| a.frame.total_cmp(&b.frame));
        }
        self.recompute_auto_handles();
    }

    pub fn add_bezier(&mut self, frame: f32, value: f32) {
        self.add_key(FCurveKey::new(frame, value, FCurveInterp::Bezier));
    }

    /// Recomputes `AutoClamped` and `Vector` handles cleanly without overshoot.
    pub fn recompute_auto_handles(&mut self) {
        let n = self.keys.len();
        if n == 0 {
            return;
        }
        if n == 1 {
            let k = &mut self.keys[0];
            if matches!(k.handle_type, HandleType::AutoClamped | HandleType::Vector) {
                k.handle_left = [k.frame - 1.0, k.value];
                k.handle_right = [k.frame + 1.0, k.value];
            }
            return;
        }
        let frames: Vec<f32> = self.keys.iter().map(|k| k.frame).collect();
        let vals: Vec<f32> = self.keys.iter().map(|k| k.value).collect();
        for i in 0..n {
            let ht = self.keys[i].handle_type;
            if ht == HandleType::Free || ht == HandleType::Aligned {
                continue;
            }
            let f = frames[i];
            let v = vals[i];
            let dx_l = if i > 0 { (f - frames[i - 1]) / 3.0 } else { (frames[i + 1] - f) / 3.0 };
            let dx_r = if i + 1 < n { (frames[i + 1] - f) / 3.0 } else { (f - frames[i - 1]) / 3.0 };
            if ht == HandleType::Vector {
                let slope_l = if i > 0 {
                    (v - vals[i - 1]) / (f - frames[i - 1]).max(1e-6)
                } else {
                    0.0
                };
                let slope_r = if i + 1 < n {
                    (vals[i + 1] - v) / (frames[i + 1] - f).max(1e-6)
                } else {
                    0.0
                };
                self.keys[i].handle_left = [f - dx_l, v - slope_l * dx_l];
                self.keys[i].handle_right = [f + dx_r, v + slope_r * dx_r];
            } else {
                // AutoClamped: monotonic slope (0 at local extrema, Fritsch-Carlson harmonic mean otherwise)
                let slope = if i == 0 || i + 1 == n {
                    0.0
                } else {
                    let s0 = (v - vals[i - 1]) / (f - frames[i - 1]).max(1e-6);
                    let s1 = (vals[i + 1] - v) / (frames[i + 1] - f).max(1e-6);
                    if s0 * s1 <= 0.0 {
                        0.0
                    } else {
                        let s = 2.0 * s0 * s1 / (s0 + s1);
                        // Clamp so handle y never overshoots neighbors
                        let max_l = (v - vals[i - 1]).abs() / dx_l.max(1e-6);
                        let max_r = (vals[i + 1] - v).abs() / dx_r.max(1e-6);
                        let lim = max_l.min(max_r);
                        s.clamp(-lim, lim)
                    }
                };
                self.keys[i].handle_left = [f - dx_l, v - slope * dx_l];
                self.keys[i].handle_right = [f + dx_r, v + slope * dx_r];
            }
        }
    }

    pub fn evaluate(&self, frame: f32) -> f32 {
        if self.muted || self.keys.is_empty() || !frame.is_finite() {
            return 0.0;
        }
        // Apply Stepped time modifier first if present.
        let mut eval_frame = frame;
        for m in &self.modifiers {
            if let FModifier::Stepped { step_size, offset } = *m {
                let step = step_size.max(1e-4);
                eval_frame = ((eval_frame - offset) / step).floor() * step + offset;
            }
        }
        // Apply Cycles time-remapping if present.
        let mut value_offset = 0.0f32;
        let f_start = self.keys[0].frame;
        let f_end = self.keys[self.keys.len() - 1].frame;
        let span = f_end - f_start;
        let v_delta = self.keys[self.keys.len() - 1].value - self.keys[0].value;
        if span > 1e-5 {
            for m in &self.modifiers {
                if let FModifier::Cycles { before, after } = *m {
                    if eval_frame < f_start && before != CycleMode::None {
                        let dist = f_start - eval_frame;
                        let cyc = (dist / span).floor() as i32 + 1;
                        let rem = span - (dist % span);
                        match before {
                            CycleMode::None => {}
                            CycleMode::Repeat => eval_frame = f_start + rem,
                            CycleMode::RepeatOffset => {
                                eval_frame = f_start + rem;
                                value_offset -= v_delta * cyc as f32;
                            }
                            CycleMode::Mirror => {
                                eval_frame = if cyc % 2 != 0 {
                                    f_start + (dist % span)
                                } else {
                                    f_start + rem
                                };
                            }
                        }
                    } else if eval_frame > f_end && after != CycleMode::None {
                        let dist = eval_frame - f_end;
                        let cyc = (dist / span).floor() as i32 + 1;
                        let rem = dist % span;
                        match after {
                            CycleMode::None => {}
                            CycleMode::Repeat => eval_frame = f_start + rem,
                            CycleMode::RepeatOffset => {
                                eval_frame = f_start + rem;
                                value_offset += v_delta * cyc as f32;
                            }
                            CycleMode::Mirror => {
                                eval_frame = if cyc % 2 != 0 {
                                    f_end - rem
                                } else {
                                    f_start + rem
                                };
                            }
                        }
                    }
                }
            }
        }

        let mut val = self.eval_raw(eval_frame) + value_offset;

        // Post-value modifiers (Noise, Limits).
        for m in &self.modifiers {
            match *m {
                FModifier::Noise { scale, strength, phase, offset } => {
                    let t = (frame + offset) / scale.max(1e-4) + phase;
                    val += value_noise_1d(t) * strength;
                }
                FModifier::Limits { min_y, max_y } => {
                    if let Some(lo) = min_y {
                        val = val.max(lo);
                    }
                    if let Some(hi) = max_y {
                        val = val.min(hi);
                    }
                }
                FModifier::Cycles { .. } | FModifier::Stepped { .. } => {}
            }
        }
        if val.is_finite() { val } else { 0.0 }
    }

    fn eval_raw(&self, frame: f32) -> f32 {
        let n = self.keys.len();
        if n == 1 || frame <= self.keys[0].frame {
            return self.keys[0].value;
        }
        if frame >= self.keys[n - 1].frame {
            return self.keys[n - 1].value;
        }
        let idx = self.keys.partition_point(|k| k.frame <= frame).saturating_sub(1).min(n - 2);
        let a = &self.keys[idx];
        let b = &self.keys[idx + 1];
        let dx = (b.frame - a.frame).max(1e-6);
        let u = ((frame - a.frame) / dx).clamp(0.0, 1.0);

        match a.interp {
            FCurveInterp::Constant => a.value,
            FCurveInterp::Linear => a.value + (b.value - a.value) * u,
            FCurveInterp::QuadEaseInOut => {
                let e = if u < 0.5 { 2.0 * u * u } else { 1.0 - (-2.0 * u + 2.0).powi(2) * 0.5 };
                a.value + (b.value - a.value) * e
            }
            FCurveInterp::Back => {
                let c1 = 1.70158f32;
                let c3 = c1 + 1.0;
                let e = 1.0 + c3 * (u - 1.0).powi(3) + c1 * (u - 1.0).powi(2);
                a.value + (b.value - a.value) * e
            }
            FCurveInterp::Bounce => {
                let e = ease_out_bounce(u);
                a.value + (b.value - a.value) * e
            }
            FCurveInterp::Elastic => {
                let e = if u <= 0.0 {
                    0.0
                } else if u >= 1.0 {
                    1.0
                } else {
                    let c4 = (2.0 * std::f32::consts::PI) / 3.0;
                    2.0f32.powf(-10.0 * u) * ((u * 10.0 - 0.75) * c4).sin() + 1.0
                };
                a.value + (b.value - a.value) * e
            }
            FCurveInterp::Bezier => eval_cubic_bezier_segment(
                [a.frame, a.value],
                a.handle_right,
                b.handle_left,
                [b.frame, b.value],
                frame,
            ),
        }
    }
}

fn ease_out_bounce(x: f32) -> f32 {
    let n1 = 7.5625f32;
    let d1 = 2.75f32;
    if x < 1.0 / d1 {
        n1 * x * x
    } else if x < 2.0 / d1 {
        let t = x - 1.5 / d1;
        n1 * t * t + 0.75
    } else if x < 2.5 / d1 {
        let t = x - 2.25 / d1;
        n1 * t * t + 0.9375
    } else {
        let t = x - 2.625 / d1;
        n1 * t * t + 0.984375
    }
}

/// Blender's exact `correct_bezpart` clamping + Newton-Raphson with bisection fallback
/// to invert $B_x(t) = x$ accurately to $< 10^{-6}$ on any monotonic cubic Bézier segment.
pub fn eval_cubic_bezier_segment(
    p0: [f32; 2],
    mut p1: [f32; 2],
    mut p2: [f32; 2],
    p3: [f32; 2],
    x: f32,
) -> f32 {
    let span = (p3[0] - p0[0]).max(1e-6);
    // Clamp handles horizontally so x(t) is guaranteed monotonic (`correct_bezpart`)!
    p1[0] = p1[0].clamp(p0[0], p3[0]);
    p2[0] = p2[0].clamp(p0[0], p3[0]);
    let l1 = p1[0] - p0[0];
    let l2 = p3[0] - p2[0];
    if l1 + l2 > span {
        let s = span / (l1 + l2);
        p1[0] = p0[0] + l1 * s;
        p1[1] = p0[1] + (p1[1] - p0[1]) * s;
        p2[0] = p3[0] - l2 * s;
        p2[1] = p3[1] + (p2[1] - p3[1]) * s;
    }

    let x0 = p0[0] as f64;
    let x1 = p1[0] as f64;
    let x2 = p2[0] as f64;
    let x3 = p3[0] as f64;
    let target = (x as f64).clamp(x0, x3);

    let bx = |t: f64| -> f64 {
        let u = 1.0 - t;
        u * u * u * x0 + 3.0 * u * u * t * x1 + 3.0 * u * t * t * x2 + t * t * t * x3
    };
    let dbx = |t: f64| -> f64 {
        let u = 1.0 - t;
        3.0 * u * u * (x1 - x0) + 6.0 * u * t * (x2 - x1) + 3.0 * t * t * (x3 - x2)
    };

    let mut lo = 0.0f64;
    let mut hi = 1.0f64;
    let mut t = ((target - x0) / (x3 - x0).max(1e-12)).clamp(0.0, 1.0);
    for _ in 0..16 {
        let fx = bx(t) - target;
        if fx.abs() < 1e-7 {
            break;
        }
        if fx < 0.0 {
            lo = t;
        } else {
            hi = t;
        }
        let df = dbx(t);
        let next = if df.abs() > 1e-10 { t - fx / df } else { 0.5 * (lo + hi) };
        t = if next > lo && next < hi { next } else { 0.5 * (lo + hi) };
    }
    let u = 1.0 - t;
    let y = u * u * u * p0[1] as f64
        + 3.0 * u * u * t * p1[1] as f64
        + 3.0 * u * t * t * p2[1] as f64
        + t * t * t * p3[1] as f64;
    y as f32
}

fn value_noise_1d(x: f32) -> f32 {
    let xi = x.floor() as i32;
    let xf = x - xi as f32;
    let u = xf * xf * (3.0 - 2.0 * xf);
    let hash = |n: i32| -> f32 {
        let mut h = (n as u32).wrapping_mul(0x27d4_eb2d);
        h ^= h >> 15;
        h = h.wrapping_mul(0x85eb_ca6b);
        h ^= h >> 13;
        ((h & 0x00ff_ffff) as f32 / 16_777_215.0) * 2.0 - 1.0
    };
    let a = hash(xi);
    let b = hash(xi.wrapping_add(1));
    a + (b - a) * u
}

// ============================================================================
// Non-Linear Animation (NLA) Multi-Track Layering Stack
// ============================================================================

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NlaBlendMode {
    #[default]
    Replace = 0,
    Add = 1,
    Subtract = 2,
    Multiply = 3,
    Combine = 4,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NlaExtrapolation {
    #[default]
    Nothing = 0,
    Hold = 1,
    HoldForward = 2,
}

#[derive(Debug, Clone)]
pub struct NlaStrip {
    pub name: String,
    pub start_frame: f32,
    pub end_frame: f32,
    pub action_start: f32,
    pub action_end: f32,
    pub scale: f32,
    pub repeat: f32,
    pub reversed: bool,
    pub blend_in: f32,
    pub blend_out: f32,
    pub blend_mode: NlaBlendMode,
    pub extrapolation: NlaExtrapolation,
    pub influence: f32,
    pub muted: bool,
    pub fcurves: Vec<FCurve>,
    pub rig_action: Option<RigAction>,
}

impl NlaStrip {
    pub fn new(name: impl Into<String>, start_frame: f32, end_frame: f32) -> Self {
        let s = start_frame;
        let e = end_frame.max(start_frame + 1e-3);
        Self {
            name: name.into(),
            start_frame: s,
            end_frame: e,
            action_start: 0.0,
            action_end: e - s,
            scale: 1.0,
            repeat: 1.0,
            reversed: false,
            blend_in: 0.0,
            blend_out: 0.0,
            blend_mode: NlaBlendMode::Replace,
            extrapolation: NlaExtrapolation::Nothing,
            influence: 1.0,
            muted: false,
            fcurves: Vec::new(),
            rig_action: None,
        }
    }

    /// Maps global timeline `frame` to `(local_action_time, effective_weight)` if active.
    pub fn sample_time_and_weight(&self, frame: f32) -> Option<(f32, f32)> {
        if self.muted || self.influence <= 1e-6 || !frame.is_finite() {
            return None;
        }
        let dur = (self.end_frame - self.start_frame).max(1e-5);
        let action_dur = (self.action_end - self.action_start).max(1e-5);
        let eff_scale = self.scale.max(1e-4);
        let eff_repeat = self.repeat.max(1e-4);

        let local_strip = if frame < self.start_frame {
            match self.extrapolation {
                NlaExtrapolation::Hold => 0.0,
                NlaExtrapolation::Nothing | NlaExtrapolation::HoldForward => return None,
            }
        } else if frame > self.end_frame {
            match self.extrapolation {
                NlaExtrapolation::Hold | NlaExtrapolation::HoldForward => dur,
                NlaExtrapolation::Nothing => return None,
            }
        } else {
            frame - self.start_frame
        };

        // Compute smooth blend_in / blend_out envelope weight.
        let mut env = 1.0f32;
        if frame >= self.start_frame && frame <= self.end_frame {
            if self.blend_in > 1e-5 && local_strip < self.blend_in {
                let u = (local_strip / self.blend_in).clamp(0.0, 1.0);
                env *= u * u * (3.0 - 2.0 * u);
            }
            let from_end = self.end_frame - frame;
            if self.blend_out > 1e-5 && from_end < self.blend_out {
                let u = (from_end / self.blend_out).clamp(0.0, 1.0);
                env *= u * u * (3.0 - 2.0 * u);
            }
        }
        let w = (self.influence * env).clamp(0.0, 1.0);
        if w <= 1e-6 {
            return None;
        }

        let norm_u = (local_strip / dur).clamp(0.0, 1.0) * eff_repeat / eff_scale;
        let cyc_u = if (local_strip - dur).abs() < 1e-5 && norm_u > 0.0 && (norm_u - norm_u.round()).abs() < 1e-5 {
            1.0
        } else {
            norm_u.fract()
        };
        let u_dir = if self.reversed { 1.0 - cyc_u } else { cyc_u };
        let local_time = self.action_start + u_dir * action_dur;
        Some((local_time, w))
    }
}

#[derive(Debug, Clone, Default)]
pub struct NlaTrack {
    pub name: String,
    pub muted: bool,
    pub solo: bool,
    pub strips: Vec<NlaStrip>,
}

impl NlaTrack {
    pub fn new(name: impl Into<String>) -> Self {
        Self { name: name.into(), muted: false, solo: false, strips: Vec::new() }
    }
}

#[derive(Debug, Clone, Default)]
pub struct NlaStack {
    pub tracks: Vec<NlaTrack>,
}

impl NlaStack {
    pub fn new() -> Self {
        Self { tracks: Vec::new() }
    }

    pub fn add_track(&mut self, name: impl Into<String>) -> usize {
        let idx = self.tracks.len();
        self.tracks.push(NlaTrack::new(name));
        idx
    }

    fn active_track_indices(&self) -> impl Iterator<Item = usize> + '_ {
        let any_solo = self.tracks.iter().any(|t| t.solo);
        self.tracks
            .iter()
            .enumerate()
            .filter(move |(_, t)| !t.muted && (!any_solo || t.solo))
            .map(|(i, _)| i)
    }

    /// Evaluates all active F-Curve strips bottom-to-top, returning a map of
    /// `data_path` (or `data_path[idx]`) -> final blended scalar value!
    pub fn evaluate_fcurves(&self, frame: f32) -> BTreeMap<String, f32> {
        use std::fmt::Write;
        let mut out: BTreeMap<String, f32> = BTreeMap::new();
        let mut key_buf = String::new();
        for ti in self.active_track_indices() {
            for strip in &self.tracks[ti].strips {
                let Some((local_t, w)) = strip.sample_time_and_weight(frame) else { continue; };
                for fc in &strip.fcurves {
                    if fc.muted || fc.keys.is_empty() {
                        continue;
                    }
                    let v = fc.evaluate(local_t);
                    let key_str: &str = if fc.array_index == 0 {
                        fc.data_path.as_str()
                    } else {
                        key_buf.clear();
                        let _ = write!(key_buf, "{}[{}]", fc.data_path, fc.array_index);
                        key_buf.as_str()
                    };
                    let blend = |cur: f32| match strip.blend_mode {
                        NlaBlendMode::Replace => cur + (v - cur) * w,
                        NlaBlendMode::Add | NlaBlendMode::Combine => cur + v * w,
                        NlaBlendMode::Subtract => cur - v * w,
                        NlaBlendMode::Multiply => cur * (1.0 + (v - 1.0) * w),
                    };
                    if let Some(slot) = out.get_mut(key_str) {
                        *slot = blend(*slot);
                    } else {
                        out.insert(key_str.to_owned(), blend(0.0));
                    }
                }
            }
        }
        out
    }

    /// Drives `ShapeKeyStack` weights directly from evaluated NLA F-Curves
    /// matching either exact shape key name or `"shapekey.<name>"`!
    pub fn apply_to_shape_keys(&self, frame: f32, stack: &mut ShapeKeyStack) -> u32 {
        let vals = self.evaluate_fcurves(frame);
        if vals.is_empty() {
            return 0;
        }
        let mut updated = 0u32;
        let mut prefixed_key = String::from("shapekey.");
        for sk in &mut stack.keys {
            let direct = vals.get(&sk.name).copied();
            let val = direct.or_else(|| {
                prefixed_key.truncate("shapekey.".len());
                prefixed_key.push_str(&sk.name);
                vals.get(&prefixed_key).copied()
            });
            if let Some(v) = val {
                sk.weight = v.clamp(sk.min_weight, sk.max_weight);
                updated += 1;
            }
        }
        updated
    }

    /// Evaluates all active `RigAction` strips bottom-to-top with full `NlaBlendMode`
    /// (`Replace`, `Add`, `Subtract`, `Multiply`, `Combine`) onto `skeleton` pose transforms
    /// in single-pass O(K + B) time (zero per-bone Vec allocations!).
    pub fn apply_to_skeleton(&self, frame: f32, skeleton: &mut Skeleton) -> u32 {
        let n_bones = skeleton.bones.len();
        if n_bones == 0 {
            return 0;
        }
        let mut applied_bones = vec![false; n_bones];
        let mut prev_kf: Vec<Option<&BoneKeyframe>> = vec![None; n_bones];
        let mut next_kf: Vec<Option<&BoneKeyframe>> = vec![None; n_bones];
        for ti in self.active_track_indices() {
            for strip in &self.tracks[ti].strips {
                let Some(ref action) = strip.rig_action else { continue; };
                let Some((local_t, w)) = strip.sample_time_and_weight(frame) else { continue; };
                prev_kf.fill(None);
                next_kf.fill(None);
                // Single O(K) pass over sorted action keyframes to find bracketing keys for ALL bones!
                for kf in &action.keyframes {
                    let bi = kf.bone_id as usize;
                    if bi >= n_bones { continue; }
                    if kf.time <= local_t {
                        prev_kf[bi] = Some(kf);
                    } else if next_kf[bi].is_none() {
                        next_kf[bi] = Some(kf);
                    }
                }
                for bi in 0..n_bones {
                    let Some((loc, rot, scl)) = interp_bracket_keys(prev_kf[bi], next_kf[bi], local_t) else {
                        continue;
                    };
                    applied_bones[bi] = true;
                    let bone = &mut skeleton.bones[bi];
                    match strip.blend_mode {
                        NlaBlendMode::Replace => {
                            for k in 0..3 {
                                bone.pose_location[k] += (loc[k] - bone.pose_location[k]) * w;
                                bone.pose_scale[k] += (scl[k] - bone.pose_scale[k]) * w;
                            }
                            bone.pose_rotation = quat_slerp(bone.pose_rotation, rot, w);
                        }
                        NlaBlendMode::Add | NlaBlendMode::Combine => {
                            for k in 0..3 {
                                bone.pose_location[k] += loc[k] * w;
                                bone.pose_scale[k] *= 1.0 + (scl[k] - 1.0) * w;
                            }
                            let delta_q = quat_slerp(quat_identity(), rot, w);
                            bone.pose_rotation = quat_norm(quat_mul(bone.pose_rotation, delta_q));
                        }
                        NlaBlendMode::Subtract => {
                            for k in 0..3 {
                                bone.pose_location[k] -= loc[k] * w;
                                let inv_s = 1.0 / scl[k].abs().max(1e-4);
                                bone.pose_scale[k] *= 1.0 + (inv_s - 1.0) * w;
                            }
                            let delta_q = quat_slerp(quat_identity(), quat_conj(rot), w);
                            bone.pose_rotation = quat_norm(quat_mul(bone.pose_rotation, delta_q));
                        }
                        NlaBlendMode::Multiply => {
                            for k in 0..3 {
                                bone.pose_location[k] *= 1.0 + (loc[k] - 1.0) * w;
                                bone.pose_scale[k] *= 1.0 + (scl[k] - 1.0) * w;
                            }
                            let delta_q = quat_slerp(quat_identity(), rot, w);
                            bone.pose_rotation = quat_norm(quat_mul(bone.pose_rotation, delta_q));
                        }
                    }
                }
            }
        }
        applied_bones.iter().filter(|&&b| b).count() as u32
    }
}

#[inline]
fn interp_bracket_keys(
    prev: Option<&BoneKeyframe>,
    next: Option<&BoneKeyframe>,
    time: f32,
) -> Option<([f32; 3], [f32; 4], [f32; 3])> {
    match (prev, next) {
        (Some(a), Some(b)) => {
            let raw_u = ((time - a.time) / (b.time - a.time).max(1e-6)).clamp(0.0, 1.0);
            let u = match a.interp {
                KeyframeInterp::Step => 0.0,
                KeyframeInterp::Linear => raw_u,
                KeyframeInterp::SmoothStep => raw_u * raw_u * (3.0 - 2.0 * raw_u),
            };
            let loc = [
                a.location[0] + (b.location[0] - a.location[0]) * u,
                a.location[1] + (b.location[1] - a.location[1]) * u,
                a.location[2] + (b.location[2] - a.location[2]) * u,
            ];
            let rot = quat_slerp(quat_norm(a.rotation), quat_norm(b.rotation), u);
            let scl = [
                a.scale[0] + (b.scale[0] - a.scale[0]) * u,
                a.scale[1] + (b.scale[1] - a.scale[1]) * u,
                a.scale[2] + (b.scale[2] - a.scale[2]) * u,
            ];
            Some((loc, rot, scl))
        }
        (Some(a), None) => Some((a.location, quat_norm(a.rotation), a.scale)),
        (None, Some(b)) => Some((b.location, quat_norm(b.rotation), b.scale)),
        (None, None) => None,
    }
}
