//! Paint layers and masks that keep how they were painted: strokes and finished pixels in their order, as long as they are worth
//! changing later. The planes of the layer, and the bitmap of the mask, stay what everything else reads. They are what the steps
//! come out as, and are painted again when a step changes.

use super::step_canvas::StrokeLaying;
pub use super::step_canvas::{StepBlend, StepContent};
use super::*;
use crate::strokes::{BrushTip, Ground, Owned, PaintSource, PaintSurface, Sampler, Stamper, Stroke, StrokeCamera, StrokePicture, StrokeRun, TileAmounts, TipShape, stamps_of};
use crate::tiled_tex::TILE_TEXELS;
use std::sync::Arc;

/// One bit for each texel of a tile.
pub(super) type TileBits = Box<[u64; TILE_TEXELS / 64]>;

#[derive(Debug, Clone)]
pub struct LayerStep {
    pub name: String,
    pub visible: bool,
    pub blend: StepBlend,
    pub opacity: f32,
    pub kind: StepKind,
}

#[derive(Debug, Clone)]
pub enum StepKind {
    /// Strokes that are mixed with each other before they are laid over the steps below. An eraser takes away only from these.
    Strokes(Arc<Vec<StrokeRun>>),
    Pixels(Arc<StepPixels>),
    /// What a tool left that is not kept as strokes, such as a smudge: the texels as they were after it.
    Patch(Arc<StepPatch>),
    /// A stroke of the paint brush here in ditto3D.
    Painted(Arc<Vec<RecordedPaintStroke>>),
    /// The same on a mask.
    PaintedMask(Arc<Vec<MaskStroke>>),
}

#[derive(Debug, Clone)]
pub enum StepPixels {
    /// As they were given, in any size.
    Pictures(Vec<StepPicture>),
    Texels(StepContent),
}

/// Finished pixels for a plane.
#[derive(Debug, Clone)]
pub struct StepPicture {
    pub plane: LayerPlane,
    pub pixels: Arc<StrokePicture>,
    /// How much of each texel is painted, or that all of it is. An opacity in `pixels` counts as well.
    pub coverage: Option<Arc<StrokePicture>>,
}

#[derive(Debug, Clone)]
pub struct StepPatch {
    pub(super) after: StepContent,
    pub(super) which: Vec<(u32, TileBits)>,
}

/// A stroke of the paint brush on a mask.
#[derive(Debug, Clone)]
pub struct MaskStroke {
    pub dabs: Vec<[f32; 3]>,
    /// What the mask comes closer to under the brush, from 0 to 1.
    pub value: f32,
    pub radius: f32,
    pub strength: f32,
    pub falloff: FalloffCurve,
    pub symmetry: SymmetryFlags,
    pub sym_origin: [f32; 3],
    pub radial_count: u32,
    pub radial_axis: u32,
    pub front_face: Option<[f32; 3]>,
    pub hardness: f32,
    pub face_group: Option<i32>,
    pub brush_alpha: Option<Arc<BrushTextureStamp>>,
    pub brush_angle_rad: f32,
}

impl MaskStroke {
    /// Takes in what follows with the same pen and brush.
    pub(super) fn goes_on_with(&mut self, next: &Self) -> bool {
        let same = (self.value, self.radius, self.strength, self.falloff, self.symmetry) == (next.value, next.radius, next.strength, next.falloff, next.symmetry)
            && (self.sym_origin, self.radial_count, self.radial_axis, self.front_face) == (next.sym_origin, next.radial_count, next.radial_axis, next.front_face)
            && (self.hardness, self.face_group, self.brush_angle_rad) == (next.hardness, next.face_group, next.brush_angle_rad);
        if same {
            self.dabs.extend_from_slice(&next.dabs);
        }
        same
    }
}

/// The steps of a layer or of a mask, the lowest first.
#[derive(Debug, Clone)]
pub struct LayerSteps {
    /// What a mask is everywhere before the first step.
    pub start: f32,
    pub steps: Vec<Arc<LayerStep>>,
    /// What they came out as. Where the layer is different, something else has painted on it.
    pub(super) result: StepContent,
}

impl StepKind {
    /// Whether it is painted again on another surface.
    pub(super) fn is_painted(&self) -> bool {
        matches!(self, Self::Strokes(_) | Self::Painted(_) | Self::PaintedMask(_))
    }

    fn is_same(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Strokes(a), Self::Strokes(b)) => Arc::ptr_eq(a, b),
            (Self::Pixels(a), Self::Pixels(b)) => Arc::ptr_eq(a, b),
            (Self::Patch(a), Self::Patch(b)) => Arc::ptr_eq(a, b),
            (Self::Painted(a), Self::Painted(b)) => Arc::ptr_eq(a, b),
            (Self::PaintedMask(a), Self::PaintedMask(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }
}

impl LayerStep {
    pub fn new(name: impl Into<String>, kind: StepKind) -> Arc<Self> {
        Arc::new(Self { name: name.into(), visible: true, blend: StepBlend::Normal, opacity: 1.0, kind })
    }

    /// Whether it paints the same as another step. Their names may differ.
    fn paints_like(&self, other: &Self) -> bool {
        (self.visible, self.blend, self.opacity) == (other.visible, other.blend, other.opacity) && self.kind.is_same(&other.kind)
    }

    pub(super) fn shows(&self) -> bool {
        self.visible && self.opacity > 0.0
    }
}

/// The model that strokes are cast on.
#[derive(Clone, Copy)]
pub struct StepGround<'a> {
    /// The part of the model that the layers belong to.
    pub mesh: &'a Mesh,
    /// The whole model, and the material slot of the part. Strokes in a view stop at what is in front.
    pub whole: Option<(&'a Mesh, u32)>,
}

/// The whole model, ready for strokes.
pub(super) struct StepSurface {
    surface: PaintSurface,
    slot: Option<u32>,
    size: (u32, u32),
    udims: (u32, u32),
    owned: Owned,
    scale: f32,
}

impl std::fmt::Debug for StepSurface {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StepSurface").field("slot", &self.slot).field("size", &self.size).field("udims", &self.udims).finish_non_exhaustive()
    }
}

/// What repainting keeps for the next time, so that a slider can be dragged. All of it can be made again.
#[derive(Debug, Clone, Default)]
pub(super) struct StepsCache {
    /// The strokes of groups, mixed with each other.
    groups: Vec<(Arc<Vec<StrokeRun>>, StepContent)>,
    /// How the steps up to one came out.
    stage: Option<Stage>,
    /// The model that the last strokes were painted on.
    surface: Option<Arc<StepSurface>>,
}

impl StepsCache {
    pub fn bytes(&self) -> usize {
        let tiles = self.groups.iter().map(|(_, content)| content).chain(self.stage.iter().map(|stage| &stage.content)).map(StepContent::painted_tiles).sum::<usize>();
        tiles * std::mem::size_of::<Tile>() + self.surface.as_ref().map_or(0, |surface| surface.bytes())
    }
}

#[derive(Debug, Clone)]
struct Stage {
    layer_id: u32,
    is_mask: bool,
    start: f32,
    steps: Vec<Arc<LayerStep>>,
    content: StepContent,
}

/// Tiles of a cached group count this much together at most.
const CACHED_TILES: usize = if cfg!(target_pointer_width = "32") { 1024 } else { 8192 };
/// A larger model isn't kept for the next strokes.
const CACHED_SURFACE_BYTES: usize = if cfg!(target_pointer_width = "32") { 48 << 20 } else { 384 << 20 };
/// Strokes that are worked out side by side before they are laid: few at first, and more while they paint little.
const SIDE_BY_SIDE: usize = 16;
const MOST_SIDE_BY_SIDE: usize = if cfg!(target_pointer_width = "32") { SIDE_BY_SIDE } else { 128 };
/// The tiles that all of them may paint together, as far as the strokes before them tell.
const TILES_SIDE_BY_SIDE: usize = 4096;

/// How many strokes come next after `count` that painted this many tiles.
fn next_side_by_side(count: usize, tiles: usize) -> usize {
    (count * TILES_SIDE_BY_SIDE / tiles.max(1)).min(count * 4).clamp(SIDE_BY_SIDE, MOST_SIDE_BY_SIDE)
}

fn sampled(picture: &StrokePicture, is_gray: bool) -> impl Fn(u32, u32, (u32, u32)) -> ([f32; 3], f32) + Sync + '_ {
    let reader = Sampler::of(picture, is_gray, 1.0, 0.0);
    move |x, y, size| reader.texel(x, y, size)
}

fn is_gray(plane: &LayerPlane) -> bool {
    !matches!(plane, LayerPlane::BaseColor | LayerPlane::Normal | LayerPlane::Emissive | LayerPlane::Custom(_))
}

/// The pixels of one picture in the form of a layer.
fn content_of(picture: &StepPicture, (w, h): (u32, u32)) -> StepContent {
    fn tiled<const N: usize>((w, h): (u32, u32), blank: [f32; N], texel: impl Fn(u32, u32) -> [f32; N] + Sync) -> TiledTex<N> {
        TiledTex::from_pieces(w, h, blank, |[x0, y0, x1, y1]| Texture {
            width: x1 - x0,
            height: y1 - y0,
            data: (y0..y1).flat_map(|y| (x0..x1).map(move |x| (x, y))).map(|(x, y)| texel(x, y)).collect(),
        })
    }
    let size = (w, h);
    let mut content = StepContent::blank(size, &BTreeMap::new(), None);
    let read = sampled(&picture.pixels, is_gray(&picture.plane));
    let cover = picture.coverage.as_deref().map(|coverage| sampled(coverage, true));
    let color = |x, y| read(x, y, size).0;
    let covered = |x, y| {
        let coverage = cover.as_ref().map_or(1.0, |cover| cover(x, y, size).0[0]);
        (coverage * read(x, y, size).1).clamp(0.0, 1.0)
    };
    let gray = |blank| tiled(size, blank, |x, y| [color(x, y)[0]]);
    let with_coverage = |blank| {
        tiled(size, blank, |x, y| {
            let [r, g, b] = color(x, y);
            [r, g, b, covered(x, y)]
        })
    };
    let opaque = |blank: [f32; 4]| {
        tiled(size, blank, |x, y| {
            let [r, g, b] = color(x, y);
            [r, g, b, 1.0]
        })
    };
    let channels = Arc::make_mut(&mut content.channels);
    let slot = match &picture.plane {
        LayerPlane::BaseColor => {
            channels.base_color = opaque(PaintChannels::BLANK_BASE_COLOR);
            0
        }
        LayerPlane::Ao => {
            channels.ao = gray([1.0]);
            0
        }
        LayerPlane::Metallic => {
            channels.metallic = tiled(size, PaintChannels::BLANK_METALLIC, |x, y| [color(x, y)[0], 0.0]);
            1
        }
        LayerPlane::Roughness | LayerPlane::Mask => {
            channels.roughness = gray(PaintChannels::BLANK_GRAY);
            2
        }
        LayerPlane::Height => {
            channels.height = gray(PaintChannels::BLANK_GRAY);
            3
        }
        LayerPlane::Normal => {
            channels.normal = opaque(PbrTextureSet::DEFAULT_NORMAL);
            3
        }
        LayerPlane::Alpha => {
            let [r, g, b, _] = PaintChannels::BLANK_BASE_COLOR;
            channels.base_color = tiled(size, PaintChannels::BLANK_BASE_COLOR, |x, y| [r, g, b, color(x, y)[0]]);
            channels.metallic = tiled(size, PaintChannels::BLANK_METALLIC, |x, y| [0.0, covered(x, y)]);
            return content;
        }
        LayerPlane::Emissive => {
            channels.emissive = with_coverage(PbrTextureSet::DEFAULT_PAINT_EMISSIVE);
            return content;
        }
        LayerPlane::Custom(name) => {
            channels.custom.insert(name.to_string(), with_coverage([0.0; 4]));
            return content;
        }
    };
    content.alpha = Arc::new(tiled(size, [0.0; 4], |x, y| std::array::from_fn(|k| if k == slot { covered(x, y) } else { 0.0 })));
    content
}

/// The stamps of a stroke for one plane or for all plain ones.
struct Pass<'a> {
    picture: Option<Sampler<'a>>,
    /// The planes that it paints, with their color and opacity.
    planes: Vec<(&'a LayerPlane, [f32; 3], f32)>,
}

fn passes(run: &StrokeRun) -> Vec<Pass<'_>> {
    let mut plain = Pass { picture: None, planes: Vec::new() };
    let mut passes = Vec::new();
    for paint in &run.paints {
        match &paint.source {
            PaintSource::Picture { picture, gain, bias } if !run.erases => {
                let picture = Some(Sampler::of(picture, is_gray(&paint.plane), *gain, *bias));
                passes.push(Pass { picture, planes: vec![(&paint.plane, [0.0; 3], paint.opacity * run.opacity)] });
            }
            PaintSource::Color(color) => plain.planes.push((&paint.plane, *color, paint.opacity * run.opacity)),
            PaintSource::Picture { .. } => plain.planes.push((&paint.plane, [0.0; 3], paint.opacity * run.opacity)),
        }
    }
    if !plain.planes.is_empty() || run.erases {
        passes.insert(0, plain);
    }
    passes
}

impl StepSurface {
    /// The `known` one if it still is the same.
    fn of(ground: StepGround, size: (u32, u32), udims: (u32, u32), known: Option<&Arc<Self>>) -> Arc<Self> {
        let (mesh, slot) = ground.whole.map_or((ground.mesh, None), |(mesh, slot)| (mesh, Some(slot)));
        let known = known.filter(|known| (known.slot, known.size, known.udims) == (slot, size, udims));
        let surface = match known {
            Some(known) => match PaintSurface::other_than(&known.surface, mesh) {
                Some(surface) => surface,
                None => return known.clone(),
            },
            None => PaintSurface::of(mesh),
        };
        let owned = Owned::of(&surface, slot, size, udims);
        let scale = surface.texture_scale(surface.triangles_of(slot));
        Arc::new(Self { surface, slot, size, udims, owned, scale })
    }

    fn bytes(&self) -> usize {
        self.surface.bytes() + self.owned.bytes()
    }

    /// The paint of one stroke with its mirrored half, for each pass.
    fn amounts(&self, run: &StrokeRun, stroke: &Stroke, passes: &[Pass], tip: &TipShape) -> Vec<Vec<(u32, TileAmounts)>> {
        let is_flat = stroke.view.is_none();
        let grounds: Vec<Ground> = match &stroke.view {
            Some(view) => [false, true].into_iter().filter_map(|mirrored| StrokeCamera::of(view, mirrored)).map(|camera| Ground::Model { surface: &self.surface, camera }).collect(),
            None => vec![Ground::Texture { scale: self.scale }],
        };
        let mut stamps = Vec::new();
        for ground in &grounds {
            stamps_of(ground, &run.brush, stroke, |stamp| stamps.push(stamp));
        }
        let culling = run.brush.culling_cosine().filter(|_| !is_flat);
        let mut stamper = Stamper::new(&self.surface, &self.owned, self.size, self.udims);
        passes
            .iter()
            .map(|pass| {
                stamps.iter().for_each(|stamp| stamper.add(stamp, tip, culling, pass.picture.as_ref()));
                stamper.finish()
            })
            .collect()
    }

    /// Paints runs of strokes over each other on nothing.
    fn paint(&self, runs: &[StrokeRun], is_mask: bool) -> StepContent {
        let mut content = StepContent::blank(self.size, &BTreeMap::new(), None);
        content.open(runs.iter().filter(|run| !run.erases).flat_map(|run| &run.paints).map(|paint| paint.plane.clone()));
        let mut side_by_side = SIDE_BY_SIDE;
        let mut known: Option<(&BrushTip, TipShape)> = None;
        for run in runs {
            let passes = passes(run);
            // A brush is often used for several runs, and making its tip takes a while.
            let (_, tip) = match known.take() {
                Some(same) if same.0 == &run.brush.tip => known.insert(same),
                _ => known.insert((&run.brush.tip, TipShape::of(&run.brush.tip))),
            };
            let mut rest = &run.strokes[..];
            while !rest.is_empty() {
                let (strokes, later) = rest.split_at(side_by_side.min(rest.len()));
                rest = later;
                let mut painted: Vec<Vec<Vec<(u32, TileAmounts)>>> = strokes.iter().map(|_| Vec::new()).collect();
                let slots = painted.as_mut_ptr() as usize;
                parallel_for(strokes.len(), 1, |from, to| {
                    for (at, stroke) in strokes.iter().enumerate().take(to).skip(from) {
                        let amounts = self.amounts(run, stroke, &passes, tip);
                        // SAFETY: each place is written by one thread, and `painted` outlives the loop.
                        unsafe { *(slots as *mut Vec<Vec<(u32, TileAmounts)>>).add(at) = amounts };
                    }
                });
                side_by_side = next_side_by_side(strokes.len(), painted.iter().flatten().map(Vec::len).sum());
                let mut tiles: BTreeMap<u32, Vec<Vec<StrokeLaying>>> = BTreeMap::new();
                for stroke in &painted {
                    let mut parts: BTreeMap<u32, Vec<StrokeLaying>> = BTreeMap::new();
                    for (pass, amounts) in passes.iter().zip(stroke) {
                        for (tile, texels) in amounts {
                            let parts = parts.entry(*tile).or_default();
                            if run.erases && pass.planes.is_empty() {
                                parts.push(StrokeLaying::Erase { plane: None, opacity: run.opacity, texels });
                            }
                            for &(plane, color, opacity) in &pass.planes {
                                parts.push(if run.erases {
                                    StrokeLaying::Erase { plane: Some(plane), opacity, texels }
                                } else {
                                    StrokeLaying::Paint { plane, color, opacity, texels }
                                });
                            }
                        }
                    }
                    parts.into_iter().for_each(|(tile, parts)| tiles.entry(tile).or_default().push(parts));
                }
                content.lay_strokes(&tiles.into_iter().collect::<Vec<_>>(), is_mask);
            }
        }
        content
    }
}

impl MaterialLayer {
    /// The steps of the layer or of its mask.
    pub fn steps(&self, of_mask: bool) -> Option<&Arc<LayerSteps>> {
        if of_mask { self.mask.steps.as_ref() } else { self.steps.as_ref() }
    }

    pub(super) fn steps_mut(&mut self, of_mask: bool) -> &mut Option<Arc<LayerSteps>> {
        if of_mask { &mut self.mask.steps } else { &mut self.steps }
    }

    /// Says that the layer or its mask came out of these steps as it is.
    pub(super) fn keep_steps(&mut self, of_mask: bool, start: f32, steps: Vec<Arc<LayerStep>>) -> bool {
        let Some(result) = self.painted_content(of_mask) else { return false };
        *self.steps_mut(of_mask) = Some(Arc::new(LayerSteps { start, steps, result }));
        true
    }

    pub(super) fn kept_steps(&self) -> [Option<Arc<LayerSteps>>; 2] {
        [self.steps.clone(), self.mask.steps.clone()]
    }

    /// Leaves only strokes in the steps, after a change of the UVs that finished texels can't follow.
    pub(super) fn drop_step_texels(&mut self) {
        for of_mask in [false, true] {
            let left = self.steps(of_mask).and_then(|steps| steps.without_texels()).map(Arc::new);
            *self.steps_mut(of_mask) = left;
        }
    }

    pub(super) fn swap_steps(&mut self, [own, mask]: [Option<Arc<LayerSteps>>; 2]) -> [Option<Arc<LayerSteps>>; 2] {
        [std::mem::replace(&mut self.steps, own), std::mem::replace(&mut self.mask.steps, mask)]
    }

    /// What the steps should come out as.
    fn painted_content(&self, of_mask: bool) -> Option<StepContent> {
        if of_mask { self.mask.bitmap.as_deref().map(StepContent::of_mask) } else { StepContent::of_layer(self) }
    }

    fn take_content(&mut self, content: &StepContent, as_mask: bool) {
        if as_mask {
            self.mask.enabled = true;
            self.mask.bitmap = Some(Arc::new(content.channels.roughness.clone()));
        } else if let MaterialLayerKind::Paint { channels, paint_alpha } = &mut self.kind {
            (*channels, *paint_alpha) = (content.channels.clone(), content.alpha.clone());
        }
    }

    /// Notes what something other than a stroke has painted since the last step.
    pub(super) fn settle_steps(&mut self) {
        for of_mask in [false, true] {
            let Some(known) = self.steps(of_mask).cloned() else { continue };
            let now = self.painted_content(of_mask).filter(|now| now.size() == known.result.size());
            let Some(now) = now else {
                *self.steps_mut(of_mask) = None;
                continue;
            };
            if now.is_same(&known.result) {
                continue;
            }
            let which = now.difference(&known.result);
            let mut steps = LayerSteps::clone(&known);
            if !which.is_empty() {
                steps.add_patch(now.clone(), which);
            }
            steps.result = now;
            *self.steps_mut(of_mask) = Some(Arc::new(steps));
        }
    }

    /// Adds the stroke that has just been painted. `before` is what the layer was, for one that has no steps yet.
    pub(super) fn add_painted(&mut self, of_mask: bool, kind: StepKind, before: impl FnOnce() -> (f32, Option<StepContent>)) {
        let Some(result) = self.painted_content(of_mask) else { return };
        let mut steps = match self.steps(of_mask) {
            Some(steps) => LayerSteps::clone(steps),
            None => {
                let (start, before) = before();
                let below = before.map(|before| LayerStep::new("", StepKind::Pixels(Arc::new(StepPixels::Texels(before)))));
                LayerSteps { start, steps: below.into_iter().collect(), result: result.clone() }
            }
        };
        steps.steps.push(LayerStep::new("", kind));
        steps.result = result;
        *self.steps_mut(of_mask) = Some(Arc::new(steps));
    }

    /// Lets `change` treat the finished texels in the steps like those of layers, for one that moves them to other UVs.
    pub(crate) fn move_steps(&mut self, change: impl Fn(&mut [MaterialLayer])) {
        for of_mask in [false, true] {
            let Some(steps) = self.steps(of_mask).cloned() else { continue };
            let size = steps.result.size();
            let mut steps = LayerSteps::clone(&steps);
            for step in &mut steps.steps {
                let kind = match &step.kind {
                    StepKind::Pixels(pixels) => {
                        let mut moved = [Self::holding(&pixels.texels(size))];
                        change(&mut moved);
                        StepContent::of_layer(&moved[0]).map(|content| StepKind::Pixels(Arc::new(StepPixels::Texels(content))))
                    }
                    StepKind::Patch(patch) => {
                        let mut layer = Self::holding(&patch.after);
                        layer.mask = MaskStack { bitmap: Some(Arc::new(plane_of(&patch.which, size))), ..MaskStack::default() };
                        let mut moved = [layer];
                        change(&mut moved);
                        StepContent::of_layer(&moved[0]).zip(moved[0].mask.bitmap.as_deref()).map(|(after, which)| {
                            StepKind::Patch(Arc::new(StepPatch { after, which: bits_of(which) }))
                        })
                    }
                    _ => None,
                };
                if let Some(kind) = kind {
                    *step = Arc::new(LayerStep { kind, ..LayerStep::clone(step) });
                }
            }
            if let Some(now) = self.painted_content(of_mask) {
                steps.result = now;
            }
            *self.steps_mut(of_mask) = Some(Arc::new(steps));
        }
    }

    /// Whether the finished texels in the steps have normals, which turn with the UVs.
    pub(crate) fn steps_have_normals(&self) -> bool {
        self.steps.iter().flat_map(|steps| &steps.steps).any(|step| match &step.kind {
            StepKind::Pixels(pixels) => match &**pixels {
                StepPixels::Texels(content) => content.has_normals(),
                StepPixels::Pictures(pictures) => pictures.iter().any(|picture| picture.plane == LayerPlane::Normal),
            },
            StepKind::Patch(patch) => patch.after.has_normals(),
            _ => false,
        })
    }

    /// A paint layer that is only a content.
    fn holding(content: &StepContent) -> Self {
        let mut stack = MaterialLayerStack::new(1, 1);
        stack.add_paint_layer("");
        let mut layer = stack.layers.remove(0);
        layer.take_content(content, false);
        layer
    }
}

fn plane_of(which: &[(u32, TileBits)], (w, h): (u32, u32)) -> TiledTex<1> {
    let mut plane = TiledTex::new(w, h, [0.0]);
    for (tile, bits) in which {
        let texels: Vec<[f32; 1]> = (0..TILE_TEXELS).map(|at| [(bits[at / 64] >> (at % 64) & 1) as f32]).collect();
        if let Ok(texels) = <Box<[[f32; 1]; TILE_TEXELS]>>::try_from(texels.into_boxed_slice()) {
            plane.swap_tile(*tile as usize, Arc::from(texels));
        }
    }
    plane
}

fn bits_of(plane: &TiledTex<1>) -> Vec<(u32, TileBits)> {
    (0..plane.tile_count())
        .filter(|&tile| !plane.is_unpainted(tile))
        .map(|tile| {
            let mut bits = Box::new([0; TILE_TEXELS / 64]);
            plane.tiles()[tile].iter().enumerate().filter(|(_, [on])| *on >= 0.5).for_each(|(at, _)| bits[at / 64] |= 1 << (at % 64));
            (tile as u32, bits)
        })
        .collect()
}

impl StepPixels {
    pub(super) fn texels(&self, size: (u32, u32)) -> StepContent {
        match self {
            Self::Texels(content) => content.clone(),
            Self::Pictures(pictures) => {
                let mut all = StepContent::blank(size, &BTreeMap::new(), None);
                all.open(pictures.iter().map(|picture| picture.plane.clone()));
                for picture in pictures {
                    all.lay_over(&content_of(picture, size), 1.0, StepBlend::Normal, false);
                }
                all
            }
        }
    }
}

impl LayerSteps {
    pub(super) fn add_patch(&mut self, after: StepContent, mut which: Vec<(u32, TileBits)>) {
        // One patch after another is one with both.
        if let Some(StepKind::Patch(last)) = self.steps.last().map(|step| &step.kind).filter(|_| self.steps.last().is_some_and(|step| step.name.is_empty() && step.shows() && step.opacity == 1.0 && step.blend == StepBlend::Normal)) {
            for (tile, bits) in &last.which {
                match which.iter_mut().find(|(known, _)| known == tile) {
                    Some((_, known)) => known.iter_mut().zip(bits.iter()).for_each(|(known, bits)| *known |= bits),
                    None => which.push((*tile, bits.clone())),
                }
            }
            self.steps.pop();
        }
        self.steps.push(LayerStep::new("", StepKind::Patch(Arc::new(StepPatch { after, which }))));
    }

    /// The steps that a change of the UVs without the old ones leaves.
    pub(super) fn without_texels(&self) -> Option<Self> {
        let steps: Vec<_> = self.steps.iter().filter(|step| step.kind.is_painted()).cloned().collect();
        (!steps.is_empty()).then(|| Self { steps, ..self.clone() })
    }
}

impl MaterialLayerStack {
    fn dims(&self) -> ((u32, u32), (u32, u32)) {
        ((self.width, self.height), (self.udim_cols, self.udim_rows))
    }

    /// Gives a paint layer, or the mask of any layer, other steps, and paints them. A mask keeps its effects. Groups of strokes in
    /// `flat` become pixels, which can't be changed later but are quicker to work with.
    pub fn set_layer_steps(&mut self, layer_id: u32, of_mask: bool, start: f32, steps: Vec<Arc<LayerStep>>, flat: &[usize], ground: StepGround) -> bool {
        let Some(layer) = find_layer_ref(&self.layers, layer_id) else { return false };
        if !of_mask && !matches!(layer.kind, MaterialLayerKind::Paint { .. }) {
            return false;
        }
        if self.stroke_undo.is_some() {
            self.end_paint_stroke();
        }
        let is_whole_edit = self.open_edit.is_none();
        if is_whole_edit {
            self.begin_edit();
        }
        let mut surface = None;
        let mut steps = steps;
        let (size, udims) = self.dims();
        for &at in flat {
            let Some(StepKind::Strokes(runs)) = steps.get(at).map(|step| &step.kind) else { continue };
            let surface = surface.get_or_insert_with(|| StepSurface::of(ground, size, udims, self.steps_cache.surface.as_ref()));
            let kind = StepKind::Pixels(Arc::new(StepPixels::Texels(surface.paint(runs, of_mask))));
            steps[at] = Arc::new(LayerStep { kind, ..LayerStep::clone(&steps[at]) });
        }
        self.repaint_steps(layer_id, of_mask, start, steps, ground, &mut surface);
        if is_whole_edit {
            self.end_edit(true);
        }
        true
    }

    /// Forgets how a layer or mask was painted. It looks the same as before.
    pub fn flatten_layer_steps(&mut self, layer_id: u32, of_mask: bool) -> bool {
        if find_layer_ref(&self.layers, layer_id).and_then(|layer| layer.steps(of_mask)).is_none() {
            return false;
        }
        let is_whole_edit = self.open_edit.is_none();
        if is_whole_edit {
            self.begin_edit();
        }
        if let Some(layer) = find_layer_mut(&mut self.layers, layer_id) {
            *layer.steps_mut(of_mask) = None;
        }
        if is_whole_edit {
            self.end_edit(true);
        }
        true
    }

    /// The steps of a layer or mask, with one for what other tools have painted since the last. A stroke that is still being
    /// painted becomes a step only when it ends.
    pub fn layer_steps(&mut self, layer_id: u32, of_mask: bool) -> Option<Arc<LayerSteps>> {
        let is_painting = self.stroke_undo.as_ref().is_some_and(|stroke| stroke.layer_id == layer_id);
        let layer = find_layer_mut(&mut self.layers, layer_id)?;
        if !is_painting {
            layer.settle_steps();
        }
        layer.steps(of_mask).cloned()
    }

    fn repaint_steps(&mut self, layer_id: u32, of_mask: bool, start: f32, steps: Vec<Arc<LayerStep>>, ground: StepGround, surface: &mut Option<Arc<StepSurface>>) {
        let (size, udims) = self.dims();
        let mut cache = std::mem::take(&mut self.steps_cache);
        let was = find_layer_ref(&self.layers, layer_id).and_then(|layer| layer.steps(of_mask)).cloned();
        let blank = StepContent::blank(size, if of_mask { &NO_CUSTOM } else { &self.custom_channels }, of_mask.then_some(start));
        // Up to the first step that changes, it all comes out as it did.
        let known = cache.stage.take().filter(|stage| {
            (stage.layer_id, stage.is_mask, stage.start, stage.content.size()) == (layer_id, of_mask, start, size)
                && stage.steps.len() <= steps.len()
                && stage.steps.iter().zip(&steps).all(|(a, b)| a.paints_like(b))
        });
        let (mut content, first) = known.map_or((blank, 0), |stage| (stage.content, stage.steps.len()));
        let changed = was.as_ref().map_or(0, |was| was.steps.iter().zip(&steps).take_while(|(a, b)| a.paints_like(b)).count()).clamp(first, steps.len());
        let mut groups = Vec::new();
        for (at, step) in steps.iter().enumerate().skip(first) {
            if at == changed {
                cache.stage = Some(Stage { layer_id, is_mask: of_mask, start, steps: steps[..at].to_vec(), content: content.clone() });
            }
            if !step.shows() {
                continue;
            }
            match &step.kind {
                StepKind::Strokes(runs) => {
                    let known = cache.groups.iter().position(|(known, painted)| Arc::ptr_eq(known, runs) && painted.size() == size).map(|at| cache.groups.swap_remove(at).1);
                    let painted = known.unwrap_or_else(|| surface.get_or_insert_with(|| StepSurface::of(ground, size, udims, cache.surface.as_ref())).paint(runs, of_mask));
                    content.lay_over(&painted, step.opacity, step.blend, of_mask);
                    groups.push((runs.clone(), painted));
                }
                StepKind::Pixels(pixels) => content.lay_over(&pixels.texels(size), step.opacity, step.blend, of_mask),
                StepKind::Patch(patch) if patch.after.size() == size => {
                    let below = content.clone();
                    content.copy_from(&patch.after, &patch.which);
                    if step.opacity < 1.0 {
                        content = below.mixed_with(&content, step.opacity);
                    }
                }
                StepKind::Patch(_) => {}
                StepKind::Painted(_) | StepKind::PaintedMask(_) => {
                    let below = content.clone();
                    content = self.paint_step(layer_id, of_mask, content, &step.kind, ground.mesh);
                    if step.opacity < 1.0 {
                        content = below.mixed_with(&content, step.opacity);
                    }
                }
            }
        }
        if changed == steps.len() && cache.stage.is_none() {
            cache.stage = Some(Stage { layer_id, is_mask: of_mask, start, steps: steps.clone(), content: content.clone() });
        }
        let mut room = CACHED_TILES;
        groups.retain(|(_, painted)| {
            let tiles = painted.painted_tiles();
            let fits = tiles <= room;
            room = room.saturating_sub(tiles);
            fits
        });
        cache.groups = groups;
        if let Some(surface) = surface {
            cache.surface = (surface.bytes() <= CACHED_SURFACE_BYTES).then(|| surface.clone());
        }
        self.steps_cache = cache;
        if let Some(was) = &was {
            content.share_with(&was.result);
        }
        let Some(layer) = find_layer_mut(&mut self.layers, layer_id) else { return };
        layer.take_content(&content, of_mask);
        layer.cache_dirty = true;
        *layer.steps_mut(of_mask) = Some(Arc::new(LayerSteps { start, steps, result: content }));
        self.mark_full_dirty();
    }

    /// Paints a stroke of the paint brush on what is below it.
    fn paint_step(&mut self, layer_id: u32, of_mask: bool, below: StepContent, kind: &StepKind, mesh: &Mesh) -> StepContent {
        if let Some(layer) = find_layer_mut(&mut self.layers, layer_id) {
            layer.take_content(&below, of_mask);
        }
        match kind {
            StepKind::Painted(records) => self.paint_records(records, Some(layer_id), mesh),
            StepKind::PaintedMask(records) => self.paint_mask_records(layer_id, records, mesh),
            _ => {}
        }
        find_layer_ref(&self.layers, layer_id).and_then(|layer| layer.painted_content(of_mask)).unwrap_or(below)
    }

    fn paint_mask_records(&mut self, layer_id: u32, strokes: &[MaskStroke], mesh: &Mesh) {
        let origin = (self.brush_sym_origin, self.brush_radial_count, self.brush_radial_axis);
        let inverted = find_layer_ref(&self.layers, layer_id).is_some_and(|layer| layer.mask.invert_final);
        self.with_brush_kept(|stack| {
            for stroke in strokes {
                (stack.brush_sym_origin, stack.brush_radial_count, stack.brush_radial_axis) = (stroke.sym_origin, stroke.radial_count, stroke.radial_axis);
                stack.brush_front_face = stroke.front_face;
                stack.brush_alpha = stroke.brush_alpha.as_deref().cloned();
                stack.brush_angle_rad = stroke.brush_angle_rad;
                stack.brush_falloff_hardness = stroke.hardness;
                stack.active_face_group = stroke.face_group;
                let value = if inverted { 1.0 - stroke.value } else { stroke.value };
                stack.paint_mask_3d_ribbon(mesh, layer_id, &stroke.dabs, value, stroke.radius, stroke.strength, stroke.falloff, stroke.symmetry);
            }
        });
        (self.brush_sym_origin, self.brush_radial_count, self.brush_radial_axis) = origin;
    }

    /// Paints all kept strokes again, on a model whose UVs or texture size are other than before.
    pub(super) fn repaint_all_steps(&mut self, ground: StepGround) -> bool {
        let mut found = all_steps(&self.layers);
        found.retain(|(.., steps)| steps.steps.iter().any(|step| step.kind.is_painted()));
        self.steps_cache = StepsCache::default();
        let mut surface = None;
        for (layer_id, of_mask, steps) in &found {
            self.repaint_steps(*layer_id, *of_mask, steps.start, steps.steps.clone(), ground, &mut surface);
        }
        self.steps_cache = StepsCache::default();
        !found.is_empty()
    }
}

static NO_CUSTOM: BTreeMap<String, CustomChannelSpec> = BTreeMap::new();

/// Every list of steps in the layers, with the layer that has it and whether it is that of its mask.
pub(super) fn all_steps(layers: &[MaterialLayer]) -> Vec<(u32, bool, Arc<LayerSteps>)> {
    let mut found = Vec::new();
    for layer in layers {
        found.extend([false, true].into_iter().filter_map(|of_mask| Some((layer.id, of_mask, layer.steps(of_mask)?.clone()))));
        if let MaterialLayerKind::Group { children, .. } = &layer.kind {
            found.extend(all_steps(children));
        }
    }
    found
}

pub(super) fn count_strokes(layers: &[MaterialLayer]) -> usize {
    let strokes = |step: &Arc<LayerStep>| match &step.kind {
        StepKind::Strokes(runs) => runs.iter().map(|run| run.strokes.len()).sum(),
        StepKind::Painted(_) | StepKind::PaintedMask(_) => 1,
        _ => 0,
    };
    all_steps(layers).iter().flat_map(|(.., steps)| &steps.steps).map(strokes).sum()
}

pub(super) fn count_dabs(layers: &[MaterialLayer]) -> usize {
    let dabs = |step: &Arc<LayerStep>| match &step.kind {
        StepKind::Painted(records) => records.iter().map(|record| record.dabs.len()).sum(),
        StepKind::PaintedMask(records) => records.iter().map(|record| record.dabs.len()).sum(),
        _ => 0,
    };
    all_steps(layers).iter().flat_map(|(.., steps)| &steps.steps).map(dabs).sum()
}

#[cfg(test)]
#[path = "layer_steps_tests.rs"]
mod tests;
