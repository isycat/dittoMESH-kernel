//! The steps of a layer as bytes, for programs that show and change them, and for the archive.
//!
//! All numbers are little endian and take four bytes. Strokes are written in full. Pictures and finished texels stay where they
//! are and are named by their place, so that changing a brush moves no texels.

use super::layer_steps::stroke_amounts::PaintAmounts;
use super::layer_steps::{LayerStep, MaskStroke, StepBlend, StepKind, StepPicture, StepPixels};
use super::*;
use crate::strokes::{BrushTip, PaintSource, SizeSpace, StoredValues, Stroke, StrokeBrush, StrokePaint, StrokePicture, StrokeRun, StrokeView, TipLaying};
use std::sync::Arc;

const VERSION: u32 = 1;
const NONE: u32 = u32::MAX;

// What a step is.
const STROKES: u32 = 0;
const PIXELS: u32 = 1;
/// The same content as that of a step before, with other settings.
const KNOWN: u32 = 2;
/// A stroke painted here in ditto3D, by its place among the steps before.
const PAINTED: u32 = 3;

/// What the bytes can name.
#[derive(Default, Clone, Copy)]
pub struct Known<'a> {
    pub steps: &'a [Arc<LayerStep>],
    /// Pictures that were handed over beforehand, for new strokes and pixels.
    pub staged: &'a [Arc<StrokePicture>],
}

/// Steps as they were read.
pub struct ReadSteps {
    pub start: f32,
    pub steps: Vec<Arc<LayerStep>>,
    /// The groups of strokes that should become pixels.
    pub flat: Vec<usize>,
}

/// The pictures that the steps show, each once and in a fixed order.
pub(super) fn pictures_of(steps: &[Arc<LayerStep>]) -> Vec<Arc<StrokePicture>> {
    let mut found: Vec<Arc<StrokePicture>> = Vec::new();
    let mut add = |picture: &Arc<StrokePicture>| {
        if !found.iter().any(|known| Arc::ptr_eq(known, picture)) {
            found.push(picture.clone());
        }
    };
    for step in steps {
        match &step.kind {
            StepKind::Strokes(runs) => {
                for run in runs.iter() {
                    if let BrushTip::Picture { picture, .. } = &run.brush.tip {
                        add(picture);
                    }
                    run.paints.iter().filter_map(|paint| if let PaintSource::Picture { picture, .. } = &paint.source { Some(picture) } else { None }).for_each(&mut add);
                }
            }
            StepKind::Pixels(pixels) => {
                if let StepPixels::Pictures(pictures) = &**pixels {
                    pictures.iter().flat_map(|picture| [Some(&picture.pixels), picture.coverage.as_ref()]).flatten().for_each(&mut add);
                }
            }
            _ => {}
        }
    }
    found
}

struct Writer<'a> {
    out: Vec<u8>,
    pictures: &'a [Arc<StrokePicture>],
}

pub(super) fn plane_code(plane: &LayerPlane) -> u32 {
    match plane {
        LayerPlane::BaseColor => 0,
        LayerPlane::Metallic => 1,
        LayerPlane::Roughness => 2,
        LayerPlane::Height => 3,
        LayerPlane::Normal => 4,
        LayerPlane::Ao => 5,
        LayerPlane::Emissive => 6,
        LayerPlane::Alpha => 7,
        LayerPlane::Custom(_) => 8,
        LayerPlane::Mask => 9,
    }
}

pub(super) fn plane_name(plane: &LayerPlane) -> &str {
    if let LayerPlane::Custom(name) = plane { name } else { "" }
}

pub(super) fn plane_of(code: u32, name: &str) -> Option<LayerPlane> {
    Some(match code {
        0 => LayerPlane::BaseColor,
        1 => LayerPlane::Metallic,
        2 => LayerPlane::Roughness,
        3 => LayerPlane::Height,
        4 => LayerPlane::Normal,
        5 => LayerPlane::Ao,
        6 => LayerPlane::Emissive,
        7 => LayerPlane::Alpha,
        8 if !name.is_empty() => LayerPlane::Custom(name.into()),
        9 => LayerPlane::Mask,
        _ => return None,
    })
}

impl Writer<'_> {
    fn int(&mut self, value: u32) {
        self.out.extend_from_slice(&value.to_le_bytes());
    }

    fn flag(&mut self, value: bool) {
        self.int(u32::from(value));
    }

    fn ints(&mut self, values: &[u32]) {
        #[cfg(target_endian = "little")]
        {
            // SAFETY: `[u32]` has no padding and little-endian wire layout matches host layout.
            let bytes = unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values)) };
            self.out.extend_from_slice(bytes);
        }
        #[cfg(not(target_endian = "little"))]
        {
            self.out.reserve(values.len() * 4);
            for value in values {
                self.out.extend_from_slice(&value.to_le_bytes());
            }
        }
    }

    fn floats(&mut self, values: &[f32]) {
        #[cfg(target_endian = "little")]
        {
            // SAFETY: `[f32]` has no padding and little-endian wire layout matches host layout.
            let bytes = unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values)) };
            self.out.extend_from_slice(bytes);
        }
        #[cfg(not(target_endian = "little"))]
        {
            self.out.reserve(values.len() * 4);
            for value in values {
                self.out.extend_from_slice(&value.to_le_bytes());
            }
        }
    }

    fn text(&mut self, text: &str) {
        self.int(text.len() as u32);
        self.out.extend_from_slice(text.as_bytes());
    }

    fn picture(&mut self, picture: &Arc<StrokePicture>) {
        let at = self.pictures.iter().position(|known| Arc::ptr_eq(known, picture)).map_or(NONE, |at| at as u32);
        self.int(at);
    }

    fn plane(&mut self, plane: &LayerPlane) {
        self.int(plane_code(plane));
        self.text(plane_name(plane));
    }

    fn brush(&mut self, brush: &StrokeBrush) {
        match &brush.tip {
            BrushTip::Round { hardness, thinnest_rim, size } => {
                self.int(0);
                self.floats(&[*hardness, *thinnest_rim]);
                self.int(*size);
            }
            BrushTip::Square => self.int(1),
            BrushTip::Picture { picture, hardness, roundness } => {
                self.int(2);
                self.picture(picture);
                self.floats(&[*hardness, *roundness]);
            }
        }
        self.floats(&[brush.size]);
        self.int(brush.size_space as u32);
        self.int(brush.laying as u32);
        self.floats(&[brush.flow, brush.spacing, brush.rotation]);
        self.flag(brush.follows_path);
        self.flag(brush.culling.is_some());
        self.floats(&[
            brush.culling.unwrap_or(0.0),
            brush.least_size,
            brush.least_flow,
            brush.depth_slack,
            brush.size_jitter,
            brush.flow_jitter,
            brush.rotation_jitter,
            brush.position_jitter,
        ]);
        self.flag(brush.jitters_nearby);
        self.flag(brush.jitters_along_path);
    }

    fn run(&mut self, run: &StrokeRun) {
        self.flag(run.erases);
        self.floats(&[run.opacity]);
        self.brush(&run.brush);
        self.int(run.paints.len() as u32);
        for paint in &run.paints {
            self.plane(&paint.plane);
            self.floats(&[paint.opacity]);
            match &paint.source {
                PaintSource::Color(color) => {
                    self.int(0);
                    self.floats(color);
                }
                PaintSource::Picture { picture, gain, bias } => {
                    self.int(1);
                    self.picture(picture);
                    self.floats(&[*gain, *bias]);
                }
            }
        }
        self.int(run.strokes.len() as u32);
        for stroke in &run.strokes {
            self.int(stroke.seed);
            self.int(stroke.view.as_ref().map_or(0, |view| 1 + u32::from(view.mirror.is_some())));
            if let Some(view) = &stroke.view {
                self.floats(&view.view);
                self.floats(&view.projection);
                self.floats(view.mirror.as_ref().map_or(&[], |mirror| &mirror[..]));
            }
            self.int(stroke.points.len() as u32);
            self.floats(stroke.points.as_flattened());
            self.int(stroke.pressure.len() as u32);
            self.floats(stroke.pressure.as_flattened());
        }
    }
}

/// What can be changed about a stroke of the paint brush here in ditto3D.
struct Painted {
    is_mask: bool,
    erases: bool,
    has_material: bool,
    channels: u32,
    dabs: usize,
    /// Radius, strength, hardness, red, green, blue, opacity, metallic, roughness, height, the glow, and the value on a mask.
    numbers: [f32; PAINTED_NUMBERS],
}

const PAINTED_NUMBERS: usize = 14;

fn painted_on_layer(records: &[RecordedPaintStroke]) -> Option<Painted> {
    let first = records.first()?;
    let brush = &first.brush;
    let [r, g, b, a] = brush.base_color;
    let [glow_r, glow_g, glow_b] = brush.emissive;
    Some(Painted {
        is_mask: false,
        erases: first.eraser,
        has_material: first.maps.is_some(),
        channels: brush.channels.0,
        dabs: records.iter().map(|record| record.dabs.len()).sum(),
        numbers: [brush.radius, brush.strength, first.hardness, r, g, b, a, brush.metallic, brush.roughness, brush.height, glow_r, glow_g, glow_b, 0.0],
    })
}

fn painted_on_mask(records: &[MaskStroke]) -> Option<Painted> {
    let first = records.first()?;
    let mut numbers = [0.0; PAINTED_NUMBERS];
    (numbers[0], numbers[1], numbers[2], numbers[13]) = (first.radius, first.strength, first.hardness, first.value);
    let dabs = records.iter().map(|record| record.dabs.len()).sum();
    Some(Painted { is_mask: true, erases: false, has_material: false, channels: 0, dabs, numbers })
}

/// Changes a stroke so that it has these numbers. What varied along it by pressure still does.
fn with_numbers(kind: &StepKind, new: &[f32; PAINTED_NUMBERS]) -> Option<StepKind> {
    let scale = |was: f32, new: f32| if was > 0.0 { new / was } else { 1.0 };
    match kind {
        StepKind::Painted(records) => {
            let was = painted_on_layer(records)?.numbers;
            if was == *new {
                return Some(kind.clone());
            }
            let (size, strength) = (scale(was[0], new[0]), scale(was[1], new[1]));
            let mut records = Vec::clone(records);
            for record in &mut records {
                let brush = &mut record.brush;
                brush.radius *= size;
                brush.strength = (brush.strength * strength).clamp(0.0, 1.0);
                if was[2] != new[2] {
                    record.hardness = new[2];
                }
                brush.base_color = [new[3], new[4], new[5], new[6]];
                (brush.metallic, brush.roughness, brush.height) = (new[7], new[8], new[9]);
                brush.emissive = [new[10], new[11], new[12]];
            }
            Some(StepKind::Painted(Arc::new(records)))
        }
        StepKind::PaintedMask(records) => {
            let was = painted_on_mask(records)?.numbers;
            if was == *new {
                return Some(kind.clone());
            }
            let (size, strength) = (scale(was[0], new[0]), scale(was[1], new[1]));
            let mut records = Vec::clone(records);
            for record in &mut records {
                record.radius *= size;
                record.strength = (record.strength * strength).clamp(0.0, 1.0);
                if was[2] != new[2] {
                    record.hardness = new[2];
                }
                record.value = new[13].clamp(0.0, 1.0);
            }
            Some(StepKind::PaintedMask(Arc::new(records)))
        }
        _ => None,
    }
}

/// Writes steps down. Each says its place, so that it can be named when they are read again.
pub fn write_steps(start: f32, steps: &[Arc<LayerStep>]) -> Vec<u8> {
    let pictures = pictures_of(steps);
    let mut w = Writer { out: Vec::new(), pictures: &pictures };
    w.int(VERSION);
    w.floats(&[start]);
    w.int(pictures.len() as u32);
    for (at, picture) in pictures.iter().enumerate() {
        let depth = match &picture.values {
            StoredValues::Bits8(_) => 0,
            StoredValues::Bits16(_) => 1,
            StoredValues::Float(_) => 2,
        };
        w.ints(&[0, at as u32, picture.width, picture.height, picture.components, depth, u32::from(picture.srgb)]);
    }
    w.int(steps.len() as u32);
    for (at, step) in steps.iter().enumerate() {
        let painted = match &step.kind {
            StepKind::Painted(records) => painted_on_layer(records),
            StepKind::PaintedMask(records) => painted_on_mask(records),
            _ => None,
        };
        w.int(match &step.kind {
            StepKind::Strokes(_) => STROKES,
            _ if painted.is_some() => PAINTED,
            _ => KNOWN,
        });
        w.int(at as u32);
        w.text(&step.name);
        w.flag(step.visible);
        w.int(step.blend as u32);
        w.floats(&[step.opacity]);
        match &step.kind {
            StepKind::Strokes(runs) => {
                w.flag(true);
                w.int(runs.len() as u32);
                runs.iter().for_each(|run| w.run(run));
            }
            _ => match painted {
                Some(painted) => {
                    w.flag(painted.is_mask);
                    w.flag(painted.erases);
                    w.flag(painted.has_material);
                    w.int(painted.channels);
                    w.int(painted.dabs as u32);
                    w.floats(&painted.numbers);
                }
                None => w.flag(matches!(step.kind, StepKind::Patch(_))),
            },
        }
    }
    w.out
}

struct Reader<'a> {
    bytes: &'a [u8],
    pictures: Vec<Arc<StrokePicture>>,
}

impl<'a> Reader<'a> {
    /// The list of pictures at the start.
    fn pictures(&mut self, had: &[Arc<StrokePicture>], staged: &[Arc<StrokePicture>]) -> Option<()> {
        for _ in 0..self.count(28)? {
            let (from, at) = (if self.flag()? { staged } else { had }, self.int()?);
            self.pictures.push(from.get(at as usize)?.clone());
            self.take(20)?;
        }
        Some(())
    }

    fn take(&mut self, count: usize) -> Option<&'a [u8]> {
        let (head, tail) = self.bytes.split_at_checked(count)?;
        self.bytes = tail;
        Some(head)
    }

    fn int(&mut self) -> Option<u32> {
        self.take(4)?.try_into().ok().map(u32::from_le_bytes)
    }

    fn flag(&mut self) -> Option<bool> {
        match self.int()? {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }

    fn float(&mut self) -> Option<f32> {
        self.int().map(f32::from_bits).filter(|value| value.is_finite())
    }

    fn floats<const N: usize>(&mut self) -> Option<[f32; N]> {
        let raw = self.take(N * 4)?;
        let mut all = [0.0; N];
        for (dst, bytes) in all.iter_mut().zip(raw.chunks_exact(4)) {
            let value = f32::from_le_bytes(bytes.try_into().unwrap());
            if !value.is_finite() {
                return None;
            }
            *dst = value;
        }
        Some(all)
    }

    fn float_arrays<const N: usize>(&mut self) -> Option<Vec<[f32; N]>> {
        let stride = N * 4;
        let count = self.count(stride)?;
        let raw = self.take(count * stride)?;
        let mut out = Vec::with_capacity(count);
        for chunk in raw.chunks_exact(stride) {
            let mut arr = [0.0f32; N];
            for (dst, bytes) in arr.iter_mut().zip(chunk.chunks_exact(4)) {
                let value = f32::from_le_bytes(bytes.try_into().unwrap());
                if !value.is_finite() {
                    return None;
                }
                *dst = value;
            }
            out.push(arr);
        }
        Some(out)
    }

    /// How many things follow that take at least `size` bytes each.
    fn count(&mut self, size: usize) -> Option<usize> {
        let count = self.int()? as usize;
        (count.checked_mul(size)? <= self.bytes.len()).then_some(count)
    }

    fn text(&mut self) -> Option<&'a str> {
        let count = self.count(1)?;
        std::str::from_utf8(self.take(count)?).ok()
    }

    fn picture(&mut self) -> Option<Arc<StrokePicture>> {
        let at = self.int()?;
        self.pictures.get(at as usize).cloned()
    }

    fn plane(&mut self) -> Option<LayerPlane> {
        let code = self.int()?;
        plane_of(code, self.text()?)
    }

    fn brush(&mut self) -> Option<StrokeBrush> {
        let tip = match self.int()? {
            0 => BrushTip::Round { hardness: self.float()?, thinnest_rim: self.float()?, size: self.int()? },
            1 => BrushTip::Square,
            2 => BrushTip::Picture { picture: self.picture()?, hardness: self.float()?, roundness: self.float()? },
            _ => return None,
        };
        let size = self.float()?;
        let size_space = match self.int()? {
            0 => SizeSpace::View,
            1 => SizeSpace::Model,
            2 => SizeSpace::Texture,
            _ => return None,
        };
        let laying = match self.int()? {
            0 => TipLaying::View,
            1 => TipLaying::Tangent,
            2 => TipLaying::Texture,
            3 => TipLaying::Wrapped,
            _ => return None,
        };
        let [flow, spacing, rotation] = self.floats()?;
        let (follows_path, culls) = (self.flag()?, self.flag()?);
        let [culling, least_size, least_flow, depth_slack, size_jitter, flow_jitter, rotation_jitter, position_jitter] = self.floats()?;
        Some(StrokeBrush {
            tip,
            size,
            size_space,
            laying,
            flow,
            spacing,
            rotation,
            follows_path,
            culling: culls.then_some(culling),
            least_size,
            least_flow,
            depth_slack,
            size_jitter,
            flow_jitter,
            rotation_jitter,
            position_jitter,
            jitters_nearby: self.flag()?,
            jitters_along_path: self.flag()?,
        })
    }

    fn stroke(&mut self) -> Option<Stroke> {
        let seed = self.int()?;
        let view = match self.int()? {
            0 => None,
            kind @ (1 | 2) => Some(StrokeView { view: self.floats()?, projection: self.floats()?, mirror: if kind == 2 { Some(self.floats()?) } else { None } }),
            _ => return None,
        };
        let points = self.float_arrays()?;
        let pressure = self.float_arrays()?;
        Some(Stroke { points, pressure, view, seed })
    }

    fn run(&mut self) -> Option<StrokeRun> {
        let (erases, opacity, brush) = (self.flag()?, self.float()?, self.brush()?);
        let paints = (0..self.count(16)?)
            .map(|_| {
                let (plane, opacity) = (self.plane()?, self.float()?);
                let source = match self.int()? {
                    0 => PaintSource::Color(self.floats()?),
                    1 => PaintSource::Picture { picture: self.picture()?, gain: self.float()?, bias: self.float()? },
                    _ => return None,
                };
                Some(StrokePaint { plane, opacity, source })
            })
            .collect::<Option<_>>()?;
        let strokes = (0..self.count(16)?).map(|_| self.stroke()).collect::<Option<_>>()?;
        Some(StrokeRun { brush, erases, opacity, paints, strokes }).filter(StrokeRun::is_sound)
    }

    fn pixels(&mut self) -> Option<StepPixels> {
        let pictures = (0..self.count(16)?).map(|_| {
            let (plane, pixels) = (self.plane()?, self.picture()?);
            let coverage = match self.int()? {
                NONE => None,
                at => Some(self.pictures.get(at as usize)?.clone()),
            };
            Some(StepPicture { plane, pixels, coverage })
        });
        Some(StepPixels::Pictures(pictures.collect::<Option<_>>()?))
    }
}

/// Reads steps for a layer, or for a mask, whose strokes and pixels are all for [`LayerPlane::Mask`]. `None` if anything in them is
/// wrong.
pub fn read_steps(bytes: &[u8], known: Known, for_mask: bool) -> Option<ReadSteps> {
    read(bytes, known.steps, &pictures_of(known.steps), known.staged, for_mask)
}

/// Reads steps from an archive, where `pictures` are those that [`pictures_of`] found when they were written.
pub(super) fn read_kept(bytes: &[u8], steps: &[Arc<LayerStep>], pictures: &[Arc<StrokePicture>], for_mask: bool) -> Option<ReadSteps> {
    read(bytes, steps, pictures, &[], for_mask)
}

/// Reads strokes that belong to no layer.
pub fn read_runs(bytes: &[u8], staged: &[Arc<StrokePicture>]) -> Option<Vec<StrokeRun>> {
    let mut r = Reader { bytes, pictures: Vec::new() };
    if r.int()? != VERSION {
        return None;
    }
    r.pictures(&[], staged)?;
    let runs = (0..r.count(16)?).map(|_| r.run()).collect::<Option<_>>()?;
    r.bytes.is_empty().then_some(runs)
}

/// What the runs came out as. Texels are counted from the row at v = 1 down.
pub fn write_amounts(runs: &[Vec<PaintAmounts>]) -> Vec<u8> {
    let own = runs.iter().flatten().filter_map(|paint| if let PaintAmounts::Own(amounts) = paint { Some(amounts) } else { None });
    let numbers: usize = own.map(|own| own.texels.len() * 2 + own.colors.len()).sum();
    let mut w = Writer { out: Vec::with_capacity(4 * numbers + 16 * runs.iter().map(Vec::len).sum::<usize>()), pictures: &[] };
    for paint in runs.iter().flatten() {
        match paint {
            PaintAmounts::LikeThatOf(earlier) => {
                w.int(1);
                w.int(*earlier as u32);
            }
            PaintAmounts::Own(own) => {
                w.int(0);
                w.int(own.components as u32);
                w.int(own.texels.len() as u32);
                w.ints(&own.texels);
                w.floats(&own.amounts);
                w.floats(&own.colors);
            }
        }
    }
    w.out
}

fn read(bytes: &[u8], known: &[Arc<LayerStep>], had: &[Arc<StrokePicture>], staged: &[Arc<StrokePicture>], for_mask: bool) -> Option<ReadSteps> {
    let mut r = Reader { bytes, pictures: Vec::new() };
    if r.int()? != VERSION {
        return None;
    }
    let start = r.float()?.clamp(0.0, 1.0);
    r.pictures(had, staged)?;
    let mut all = ReadSteps { start, steps: Vec::new(), flat: Vec::new() };
    let suits = |plane: &LayerPlane| matches!(plane, LayerPlane::Mask) == for_mask;
    for _ in 0..r.count(24)? {
        let (kind, from) = (r.int()?, r.int()?);
        let name = r.text()?.to_owned();
        let visible = r.flag()?;
        let blend = StepBlend::from_u32(r.int()?)?;
        let opacity = r.float()?.clamp(0.0, 1.0);
        let old = || known.get(from as usize).map(|step| &step.kind);
        let kind = match kind {
            STROKES => {
                if !r.flag()? {
                    all.flat.push(all.steps.len());
                }
                let runs = (0..r.count(16)?).map(|_| r.run()).collect::<Option<Vec<_>>>()?;
                if !runs.iter().flat_map(|run| &run.paints).all(|paint| suits(&paint.plane)) {
                    return None;
                }
                StepKind::Strokes(Arc::new(runs))
            }
            PIXELS => {
                let pixels = r.pixels()?;
                if matches!(&pixels, StepPixels::Pictures(pictures) if !pictures.iter().all(|picture| suits(&picture.plane) && picture.pixels.is_whole())) {
                    return None;
                }
                StepKind::Pixels(Arc::new(pixels))
            }
            KNOWN => {
                r.take(4)?;
                old()?.clone()
            }
            PAINTED => {
                r.take(20)?;
                with_numbers(old()?, &r.floats()?)?
            }
            _ => return None,
        };
        all.steps.push(Arc::new(LayerStep { name, visible, blend, opacity, kind }));
    }
    r.bytes.is_empty().then_some(all)
}
