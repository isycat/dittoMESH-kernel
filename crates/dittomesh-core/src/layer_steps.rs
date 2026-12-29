//! Paint layers and masks that keep how they were painted: strokes and finished pixels in their order, as long as they are worth
//! changing later. The planes of the layer, and the bitmap of the mask, stay what everything else reads. They are what the steps
//! come out as, and are painted again when a step changes.

use super::step_canvas::StrokeLaying;
pub use super::step_canvas::{StepBlend, StepContent};
use super::*;
use crate::strokes::{BrushTip, Ground, Owned, PaintSource, PaintSurface, Meeting, RowShare, Sampler, Stamp, Stamper, Stroke, StrokeCamera, StrokePicture, StrokeRun, TileAmounts, TipLaying, TipShape, meetings_of, stamps_of};
use crate::tiled_tex::TILE_TEXELS;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};

#[path = "stroke_amounts.rs"]
pub mod stroke_amounts;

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
    surface: Arc<PaintSurface>,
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
        TiledTex::from_tile_buf(w, h, blank, |[x0, y0, x1, y1], buf| {
            let mut idx = 0;
            for y in y0..y1 {
                for x in x0..x1 {
                    buf[idx] = texel(x, y);
                    idx += 1;
                }
            }
        })
    }
    fn tiled_with_alpha<const N: usize>(
        (w, h): (u32, u32),
        blank: [f32; N],
        slot: usize,
        texel: impl Fn(u32, u32) -> ([f32; N], f32) + Sync,
    ) -> (TiledTex<N>, TiledTex<4>) {
        TiledTex::from_tile_pair(w, h, blank, [0.0; 4], |[x0, y0, x1, y1], val_buf, alpha_buf| {
            let mut idx = 0;
            for y in y0..y1 {
                for x in x0..x1 {
                    let (v, cov) = texel(x, y);
                    val_buf[idx] = v;
                    let mut a = [0.0f32; 4];
                    a[slot] = cov;
                    alpha_buf[idx] = a;
                    idx += 1;
                }
            }
        })
    }
    let size = (w, h);
    let mut content = StepContent::blank(size, &BTreeMap::new(), None);
    let read = sampled(&picture.pixels, is_gray(&picture.plane));
    let cover = picture.coverage.as_deref().map(|coverage| sampled(coverage, true));
    let read_cov = |x: u32, y: u32| -> ([f32; 3], f32) {
        let (rgb, a) = read(x, y, size);
        let cov = cover.as_ref().map_or(1.0, |c| c(x, y, size).0[0]);
        (rgb, (cov * a).clamp(0.0, 1.0))
    };
    let with_coverage = |blank| {
        tiled(size, blank, |x, y| {
            let ([r, g, b], a) = read_cov(x, y);
            [r, g, b, a]
        })
    };
    let channels = Arc::make_mut(&mut content.channels);
    match &picture.plane {
        LayerPlane::BaseColor => {
            let (plane, alpha) = tiled_with_alpha(size, PaintChannels::BLANK_BASE_COLOR, 0, |x, y| {
                let ([r, g, b], cov) = read_cov(x, y);
                ([r, g, b, 1.0], cov)
            });
            channels.base_color = plane;
            content.alpha = Arc::new(alpha);
        }
        LayerPlane::Ao => {
            let (plane, alpha) = tiled_with_alpha(size, [1.0], 0, |x, y| {
                let (rgb, cov) = read_cov(x, y);
                ([rgb[0]], cov)
            });
            channels.ao = plane;
            content.alpha = Arc::new(alpha);
        }
        LayerPlane::Metallic => {
            let (plane, alpha) = tiled_with_alpha(size, PaintChannels::BLANK_METALLIC, 1, |x, y| {
                let (rgb, cov) = read_cov(x, y);
                ([rgb[0], 0.0], cov)
            });
            channels.metallic = plane;
            content.alpha = Arc::new(alpha);
        }
        LayerPlane::Roughness | LayerPlane::Mask => {
            let (plane, alpha) = tiled_with_alpha(size, PaintChannels::BLANK_GRAY, 2, |x, y| {
                let (rgb, cov) = read_cov(x, y);
                ([rgb[0]], cov)
            });
            channels.roughness = plane;
            content.alpha = Arc::new(alpha);
        }
        LayerPlane::Height => {
            let (plane, alpha) = tiled_with_alpha(size, PaintChannels::BLANK_GRAY, 3, |x, y| {
                let (rgb, cov) = read_cov(x, y);
                ([rgb[0]], cov)
            });
            channels.height = plane;
            content.alpha = Arc::new(alpha);
        }
        LayerPlane::Normal => {
            let (plane, alpha) = tiled_with_alpha(size, PbrTextureSet::DEFAULT_NORMAL, 3, |x, y| {
                let ([r, g, b], cov) = read_cov(x, y);
                ([r, g, b, 1.0], cov)
            });
            channels.normal = plane;
            content.alpha = Arc::new(alpha);
        }
        LayerPlane::Alpha => {
            let [r, g, b, _] = PaintChannels::BLANK_BASE_COLOR;
            let (base_color, metallic) = TiledTex::from_tile_pair(
                w,
                h,
                PaintChannels::BLANK_BASE_COLOR,
                PaintChannels::BLANK_METALLIC,
                |[x0, y0, x1, y1], bc_buf, mt_buf| {
                    let mut idx = 0;
                    for y in y0..y1 {
                        for x in x0..x1 {
                            let (rgb, cov) = read_cov(x, y);
                            bc_buf[idx] = [r, g, b, rgb[0]];
                            mt_buf[idx] = [0.0, cov];
                            idx += 1;
                        }
                    }
                },
            );
            channels.base_color = base_color;
            channels.metallic = metallic;
        }
        LayerPlane::Emissive => {
            channels.emissive = with_coverage(PbrTextureSet::DEFAULT_PAINT_EMISSIVE);
        }
        LayerPlane::Custom(name) => {
            channels.custom.insert(name.to_string(), with_coverage([0.0; 4]));
        }
    }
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
        Arc::new(Self::on(Arc::new(surface), slot, size, udims))
    }

    fn on(surface: Arc<PaintSurface>, slot: Option<u32>, size: (u32, u32), udims: (u32, u32)) -> Self {
        let owned = Owned::of(&surface, slot, size, udims);
        let scale = surface.texture_scale(surface.triangles_of(slot));
        Self { surface, slot, size, udims, owned, scale }
    }

    fn bytes(&self) -> usize {
        self.surface.bytes() + self.owned.bytes()
    }

    /// What one stroke is painted on, with its mirrored half.
    fn grounds(&self, stroke: &Stroke) -> Vec<Ground<'_>> {
        match &stroke.view {
            Some(view) => [false, true].into_iter().filter_map(|mirrored| StrokeCamera::of(view, mirrored)).map(|camera| Ground::Model { surface: &self.surface, camera }).collect(),
            None => vec![Ground::Texture { scale: self.scale }],
        }
    }

    /// The stamps of one stroke with its mirrored half.
    fn stamps(&self, run: &StrokeRun, stroke: &Stroke) -> Vec<Stamp> {
        let mut stamps = Vec::new();
        for ground in &self.grounds(stroke) {
            stamps_of(ground, &run.brush, stroke, |stamp| stamps.push(stamp));
        }
        stamps
    }

    /// Into how many shares a stroke is worth being split. It paints the same with any number.
    fn shares(&self, stamps: &[Stamp]) -> u32 {
        let texels = |stamp: &Stamp| {
            let side = if stamp.laying == TipLaying::Texture { 1.0 } else { self.scale };
            let across = 2.0 * stamp.radius / side * (self.size.0 / self.udims.0) as f32;
            f64::from((across * across).min(self.size.0 as f32 * self.size.1 as f32))
        };
        let shares = (stamps.iter().map(texels).sum::<f64>() / TEXELS_IN_SHARE) as u32;
        let most = || 2 * std::thread::available_parallelism().map_or(1, |threads| threads.get() as u32);
        // Rows of tiles that lie apart are shared out evenly, whatever the shape of the stroke.
        if shares > 1 { shares.min(most()).min(self.size.1.div_ceil(1 << DIRTY_TILE_SHIFT)) } else { 1 }
    }

    /// Paints runs of strokes over each other on nothing.
    fn paint(&self, runs: &[StrokeRun], is_mask: bool) -> StepContent {
        let mut content = StepContent::blank(self.size, &BTreeMap::new(), None);
        content.open(runs.iter().filter(|run| !run.erases).flat_map(|run| &run.paints).map(|paint| paint.plane.clone()));
        let runs = PlannedRun::all(runs);
        let strokes: Vec<(&PlannedRun, &Stroke)> = runs.iter().flat_map(|run| run.run.strokes.iter().map(move |stroke| (run, stroke))).collect();
        let mut first = 0;
        while first < strokes.len() {
            let work = StrokeWork::new(self, &strokes[first..]);
            parallel_for(THREADS_AT_WORK, 1, |_, _| work.do_all());
            let (count, painted) = work.finish();
            content.lay_strokes(&laid_by_tile(&strokes[first..], &painted), is_mask);
            first += count;
        }
        content
    }
}

/// Texels under all stamps of a stroke, counted anew for each stamp, that are worth a share of their own.
const TEXELS_IN_SHARE: f64 = 1e6;
/// So many stamps of a shared stroke look for their triangles at once.
const STAMPS_AT_ONCE: usize = 64;
/// More than any pool of threads has, so that each of them gets a call.
const THREADS_AT_WORK: usize = 128;
/// Strokes are worked out side by side until they have painted this many tiles, and then laid.
const TILES_SIDE_BY_SIDE: usize = if cfg!(target_pointer_width = "32") { 1024 } else { 8192 };

/// A run of strokes with what all of them need.
struct PlannedRun<'a> {
    run: &'a StrokeRun,
    tip: Arc<TipShape>,
    passes: Vec<Pass<'a>>,
}

impl<'a> PlannedRun<'a> {
    fn all(runs: &'a [StrokeRun]) -> Vec<Self> {
        // A brush is often used for several runs, and making its tip takes a while.
        let mut tips: Vec<(&BrushTip, OnceLock<Arc<TipShape>>)> = Vec::new();
        let places: Vec<usize> = runs
            .iter()
            .map(|run| {
                tips.iter().rposition(|(tip, _)| tip.is_same(&run.brush.tip)).unwrap_or_else(|| {
                    tips.push((&run.brush.tip, OnceLock::new()));
                    tips.len() - 1
                })
            })
            .collect();
        parallel_for(tips.len(), 1, |from, to| {
            for (tip, shape) in &tips[from..to] {
                shape.get_or_init(|| Arc::new(TipShape::of(tip)));
            }
        });
        let tip = |at: usize| tips[at].1.get_or_init(|| Arc::new(TipShape::of(tips[at].0))).clone();
        runs.iter().zip(places).map(|(run, at)| Self { run, tip: tip(at), passes: passes(run) }).collect()
    }
}

/// What one share of a stroke has painted, for each pass.
struct PaintedShare {
    stroke: usize,
    passes: Vec<Vec<(u32, TileAmounts)>>,
}

/// A stroke that several threads paint together.
struct SharedStroke {
    stroke: usize,
    stamps: Vec<Stamp>,
    /// What each [`STAMPS_AT_ONCE`] of the stamps may paint. Nothing on the flat texture, where that needs no search.
    meetings: Vec<OnceLock<Vec<Meeting>>>,
    /// How many of them are still missing.
    missing: AtomicUsize,
    shares: u32,
}

/// Strokes that several threads work out, beginning with the first. All of them are done up to one, when enough tiles are painted.
struct StrokeWork<'a> {
    surface: &'a StepSurface,
    strokes: &'a [(&'a PlannedRun<'a>, &'a Stroke)],
    left: Mutex<WorkLeft>,
    /// Shares have come up, or no more will.
    changed: Condvar,
}

#[derive(Default)]
struct WorkLeft {
    next: usize,
    tiles: usize,
    /// How much work is under way that may bring more.
    looking: usize,
    /// Parts of shared strokes, which come before the next stroke.
    parts: Vec<Work>,
    painted: Vec<PaintedShare>,
}

enum Work {
    Stroke(usize),
    /// Finds what some stamps of a shared stroke may paint.
    Meetings(Arc<SharedStroke>, usize),
    Share(Arc<SharedStroke>, u32),
}

impl<'a> StrokeWork<'a> {
    fn new(surface: &'a StepSurface, strokes: &'a [(&'a PlannedRun<'a>, &'a Stroke)]) -> Self {
        Self { surface, strokes, left: Mutex::default(), changed: Condvar::new() }
    }

    fn lock(&self) -> MutexGuard<'_, WorkLeft> {
        self.left.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn next(&self) -> Option<Work> {
        let mut left = self.lock();
        loop {
            if let Some(part) = left.parts.pop() {
                return Some(part);
            }
            if left.next < self.strokes.len() && (left.tiles < TILES_SIDE_BY_SIDE || left.next == 0) {
                left.next += 1;
                left.looking += 1;
                return Some(Work::Stroke(left.next - 1));
            }
            if left.looking == 0 {
                return None;
            }
            left = self.changed.wait(left).unwrap_or_else(PoisonError::into_inner);
        }
    }

    fn do_all(&self) {
        while let Some(work) = self.next() {
            match work {
                Work::Stroke(at) => self.look_at(at),
                Work::Meetings(stroke, at) => self.meet(&stroke, at),
                Work::Share(stroke, at) => {
                    let share = RowShare { at, of: stroke.shares };
                    self.paint(stroke.stroke, share, |stamper, run, culling, picture| {
                        if stroke.meetings.is_empty() {
                            stroke.stamps.iter().for_each(|stamp| stamper.add(stamp, &run.tip, culling, picture));
                        } else {
                            stamper.add_met(&stroke.stamps, stroke.meetings.iter().filter_map(OnceLock::get).flatten(), &run.tip, culling, picture);
                        }
                    });
                }
            }
        }
    }

    fn culling(&self, at: usize) -> Option<f32> {
        let (run, stroke) = self.strokes[at];
        run.run.brush.culling_cosine().filter(|_| stroke.view.is_some())
    }

    fn look_at(&self, at: usize) {
        let looking = Looking(self);
        let (run, stroke) = self.strokes[at];
        let stamps = self.surface.stamps(run.run, stroke);
        let shares = self.surface.shares(&stamps);
        if shares == 1 {
            drop(looking);
            return self.paint(at, RowShare::ALL, |stamper, run, culling, picture| stamps.iter().for_each(|stamp| stamper.add(stamp, &run.tip, culling, picture)));
        }
        let is_flat = stamps.iter().all(|stamp| stamp.laying == TipLaying::Texture);
        let parts = if is_flat { 0 } else { stamps.len().div_ceil(STAMPS_AT_ONCE) };
        let stroke = Arc::new(SharedStroke { stroke: at, stamps, meetings: (0..parts).map(|_| OnceLock::new()).collect(), missing: AtomicUsize::new(parts), shares });
        if is_flat {
            self.share_out(&stroke);
        } else {
            let mut left = self.lock();
            left.looking += parts;
            left.parts.extend((0..parts).map(|part| Work::Meetings(stroke.clone(), part)));
        }
    }

    fn share_out(&self, stroke: &Arc<SharedStroke>) {
        self.lock().parts.extend((0..stroke.shares).map(|share| Work::Share(stroke.clone(), share)));
    }

    fn meet(&self, stroke: &Arc<SharedStroke>, part: usize) {
        let _looking = Looking(self);
        let (surface, first) = (self.surface, part * STAMPS_AT_ONCE);
        let stamps = &stroke.stamps[first..stroke.stamps.len().min(first + STAMPS_AT_ONCE)];
        stroke.meetings[part].get_or_init(|| meetings_of(&surface.owned, stamps, first, &self.strokes[stroke.stroke].0.tip, self.culling(stroke.stroke)));
        if stroke.missing.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.share_out(stroke);
        }
    }

    /// Paints some rows of tiles for each pass of a stroke, with what `add` stamps there.
    fn paint(&self, at: usize, share: RowShare, add: impl Fn(&mut Stamper, &PlannedRun, Option<f32>, Option<&Sampler>)) {
        let (run, culling) = (self.strokes[at].0, self.culling(at));
        let StepSurface { surface, owned, size, udims, .. } = self.surface;
        let mut stamper = Stamper::new(surface, owned, *size, *udims, share);
        let paint = |pass: &Pass| {
            add(&mut stamper, run, culling, pass.picture.as_ref());
            stamper.finish()
        };
        let passes: Vec<_> = run.passes.iter().map(paint).collect();
        let mut left = self.lock();
        left.tiles += passes.iter().map(Vec::len).sum::<usize>();
        left.painted.push(PaintedShare { stroke: at, passes });
    }

    /// How many strokes are done, and what they have painted, in their order.
    fn finish(self) -> (usize, Vec<PaintedShare>) {
        let mut left = self.left.into_inner().unwrap_or_else(PoisonError::into_inner);
        left.painted.sort_by_key(|share| share.stroke);
        (left.next, left.painted)
    }
}

/// Lets the others go on when a thread has looked at a stroke, even if that failed.
struct Looking<'a, 'b>(&'a StrokeWork<'b>);

impl Drop for Looking<'_, '_> {
    fn drop(&mut self) {
        self.0.lock().looking -= 1;
        self.0.changed.notify_all();
    }
}

/// What each tile gets from the strokes, in their order.
fn laid_by_tile<'a>(strokes: &'a [(&PlannedRun, &Stroke)], painted: &'a [PaintedShare]) -> Vec<(u32, Vec<Vec<StrokeLaying<'a>>>)> {
    let mut tiles: crate::det_hash::DetHashMap<u32, Vec<Vec<StrokeLaying>>> = crate::det_hash::DetHashMap::default();
    let mut parts: crate::det_hash::DetHashMap<u32, Vec<StrokeLaying>> = crate::det_hash::DetHashMap::default();
    for share in painted {
        let run = strokes[share.stroke].0;
        parts.clear();
        for (pass, amounts) in run.passes.iter().zip(&share.passes) {
            for (tile, texels) in amounts {
                let entry = parts.entry(*tile).or_default();
                if run.run.erases && pass.planes.is_empty() {
                    entry.push(StrokeLaying::Erase { plane: None, opacity: run.run.opacity, texels });
                }
                for &(plane, color, opacity) in &pass.planes {
                    entry.push(if run.run.erases {
                        StrokeLaying::Erase { plane: Some(plane), opacity, texels }
                    } else {
                        StrokeLaying::Paint { plane, color, opacity, texels }
                    });
                }
            }
        }
        for (tile, list) in parts.drain() {
            tiles.entry(tile).or_default().push(list);
        }
    }
    let mut out: Vec<_> = tiles.into_iter().collect();
    out.sort_unstable_by_key(|(tile, _)| *tile);
    out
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
            if of_mask && self.mask.bitmap.as_deref().is_some_and(|bitmap| known.result.is_mask(bitmap)) {
                continue;
            }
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
        let mut texels = Box::new([[0.0f32; 1]; TILE_TEXELS]);
        for (wi, &word) in bits.iter().enumerate() {
            let mut w = word;
            let base = wi * 64;
            while w != 0 {
                let bit = w.trailing_zeros() as usize;
                texels[base + bit] = [1.0];
                w &= w - 1;
            }
        }
        plane.swap_tile(*tile as usize, Arc::from(texels));
    }
    plane
}

fn bits_of(plane: &TiledTex<1>) -> Vec<(u32, TileBits)> {
    let n = plane.tile_count();
    let tiles = plane.tiles();
    let tile_bits = |tile: usize| -> TileBits {
        let mut bits = Box::new([0u64; TILE_TEXELS / 64]);
        for (at, &[on]) in tiles[tile].iter().enumerate() {
            if on >= 0.5 {
                bits[at >> 6] |= 1u64 << (at & 63);
            }
        }
        bits
    };
    if n < 64 {
        return (0..n).filter(|&tile| !plane.is_unpainted(tile)).map(|tile| (tile as u32, tile_bits(tile))).collect();
    }
    crate::pool::map_parts(n, 32, |range| {
        let mut out = Vec::new();
        for tile in range {
            if !plane.is_unpainted(tile) {
                out.push((tile as u32, tile_bits(tile)));
            }
        }
        out
    })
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
            if which.len().saturating_mul(last.which.len()) > 256 {
                let mut index: crate::det_hash::DetHashMap<u32, usize> =
                    crate::det_hash::det_map_with_capacity(which.len() + last.which.len());
                for (i, &(tile, _)) in which.iter().enumerate() {
                    index.insert(tile, i);
                }
                for (tile, bits) in &last.which {
                    if let Some(&at) = index.get(tile) {
                        which[at].1.iter_mut().zip(bits.iter()).for_each(|(known, bits)| *known |= bits);
                    } else {
                        index.insert(*tile, which.len());
                        which.push((*tile, bits.clone()));
                    }
                }
            } else {
                for (tile, bits) in &last.which {
                    match which.iter_mut().find(|(known, _)| known == tile) {
                        Some((_, known)) => known.iter_mut().zip(bits.iter()).for_each(|(known, bits)| *known |= bits),
                        None => which.push((*tile, bits.clone())),
                    }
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
        let layer = find_layer_ref(&self.layers, layer_id);
        let was = layer.and_then(|layer| layer.steps(of_mask)).cloned();
        let before = layer.filter(|layer| !of_mask || layer.mask.enabled).and_then(|layer| layer.painted_content(of_mask));
        let blank = StepContent::blank(size, if of_mask { &NO_CUSTOM } else { &self.custom_channels }, of_mask.then_some(start));
        // Up to the first step that changes, it all comes out as it did.
        let known = cache.stage.take().filter(|stage| {
            (stage.layer_id, stage.is_mask, stage.start, stage.content.size()) == (layer_id, of_mask, start, size)
                && stage.steps.len() <= steps.len()
                && stage.steps.iter().zip(&steps).all(|(a, b)| a.paints_like(b))
        });
        let (mut content, first) = known.map_or((blank, 0), |stage| (stage.content, stage.steps.len()));
        let changed = was.as_ref().map_or(0, |was| was.steps.iter().zip(&steps).take_while(|(a, b)| a.paints_like(b)).count()).clamp(first, steps.len());
        let mut groups: Vec<(Arc<Vec<StrokeRun>>, StepContent)> = Vec::new();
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
                    let below = (step.opacity < 1.0).then(|| content.clone());
                    content.copy_from(&patch.after, &patch.which);
                    if let Some(below) = below {
                        content = below.mixed_with(&content, step.opacity);
                    }
                }
                StepKind::Patch(_) => {}
                StepKind::Painted(_) | StepKind::PaintedMask(_) => {
                    let below = (step.opacity < 1.0).then(|| content.clone());
                    content = self.paint_step(layer_id, of_mask, content, &step.kind, ground.mesh);
                    if let Some(below) = below {
                        content = below.mixed_with(&content, step.opacity);
                    }
                }
            }
        }
        if changed == steps.len() && cache.stage.is_none() {
            cache.stage = Some(Stage { layer_id, is_mask: of_mask, start, steps: steps.clone(), content: content.clone() });
        }
        // Hidden groups show again soon, and so do those of a layer that is changed in turn with this one.
        groups.append(&mut cache.groups);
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
        let changed = before.filter(|_| layer.mask.is_local()).and_then(|before| content.changed_tiles(&before, of_mask));
        *layer.steps_mut(of_mask) = Some(Arc::new(LayerSteps { start, steps, result: content }));
        match changed {
            Some(tiles) => self.mark_changed_tiles(layer_id, tiles),
            None => self.mark_full_dirty(),
        }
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
                stack.brush_alpha = stroke.brush_alpha.clone();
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
