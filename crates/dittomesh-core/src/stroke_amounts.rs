//! Strokes on a model without any layers: how much each run of strokes paints on every texel. An importer mixes that itself.

use super::*;

#[path = "smudge.rs"]
pub mod smudge;

/// How much a run paints for one of its paints, on the texels that it touches at all.
pub struct RunAmounts {
    /// From the row at v = 1 down.
    pub texels: Vec<u32>,
    pub amounts: Vec<f32>,
    /// How many numbers the color of each texel has: none for a paint that is the same everywhere.
    pub components: usize,
    pub colors: Vec<f32>,
}

/// What comes out for a paint of a run.
pub enum PaintAmounts {
    Own(RunAmounts),
    /// The same as for an earlier paint of the run.
    LikeThatOf(usize),
}

/// A model to cast strokes on. It keeps what was prepared for the last texture sizes and material slots.
pub struct StrokeModel {
    surface: Arc<PaintSurface>,
    prepared: Vec<Arc<StepSurface>>,
}

const MOST_PREPARED: usize = 4;

/// The paints of a run that come out in the same way: painted by one pass, with one opacity.
struct Kind<'a> {
    pass: usize,
    opacity: f32,
    plane: Option<&'a LayerPlane>,
}

/// What strokes have added up to on a tile.
struct Mixed {
    amounts: Box<[f32; TILE_TEXELS]>,
    colors: Option<Box<[[f32; 3]; TILE_TEXELS]>>,
}

impl Mixed {
    fn blank(has_colors: bool) -> Self {
        let zeros = |_| vec![[0.0; 3]; TILE_TEXELS].into_boxed_slice().try_into().ok();
        Self { amounts: Box::new([0.0; TILE_TEXELS]), colors: has_colors.then_some(()).and_then(zeros) }
    }

    fn lay(&mut self, painted: &TileAmounts, opacity: f32) {
        let side = 1 << DIRTY_TILE_SHIFT;
        let range = painted.rows.0 * side..(painted.rows.1 + 1) * side;
        if let (Some(mixed), Some(new)) = (self.colors.as_deref_mut(), painted.colors.as_deref()) {
            for texel in range {
                let amount = painted.amounts[texel] * opacity;
                if amount.is_nan() || amount <= 0.0 {
                    continue;
                }
                let kept = self.amounts[texel] * (1.0 - amount);
                let covered = amount + kept;
                let dst = &mut mixed[texel];
                let src = new[texel];
                if kept > 0.0 {
                    let inv_covered = 1.0 / covered;
                    dst[0] = (src[0] * amount + dst[0] * kept) * inv_covered;
                    dst[1] = (src[1] * amount + dst[1] * kept) * inv_covered;
                    dst[2] = (src[2] * amount + dst[2] * kept) * inv_covered;
                } else {
                    *dst = src;
                }
                self.amounts[texel] = covered;
            }
        } else {
            for texel in range {
                let amount = painted.amounts[texel] * opacity;
                if amount.is_nan() || amount <= 0.0 {
                    continue;
                }
                let kept = self.amounts[texel] * (1.0 - amount);
                self.amounts[texel] = amount + kept;
            }
        }
    }
}

/// The kinds of a run, and which one each of its paints has.
fn kinds_of<'a>(run: &PlannedRun<'a>) -> (Vec<Kind<'a>>, Vec<usize>) {
    let mut kinds: Vec<Kind> = Vec::new();
    let mut pictures = 0;
    let places = run.run.paints.iter().map(|paint| {
        let opacity = paint.opacity * run.run.opacity;
        let has_picture = !run.run.erases && matches!(paint.source, PaintSource::Picture { .. });
        if has_picture {
            // Each picture has a pass of its own, in this order, behind the one for all plain paints.
            pictures += 1;
            let first = run.passes.iter().take_while(|pass| pass.picture.is_none()).count();
            kinds.push(Kind { pass: first + pictures - 1, opacity, plane: Some(&paint.plane) });
            return kinds.len() - 1;
        }
        kinds.iter().position(|kind| kind.plane.is_none() && kind.opacity == opacity).unwrap_or_else(|| {
            kinds.push(Kind { pass: 0, opacity, plane: None });
            kinds.len() - 1
        })
    });
    let places = places.collect();
    (kinds, places)
}

impl StrokeModel {
    /// The surface has three corners for each triangle, and `slots` says which material each triangle has.
    pub fn new(positions: Vec<[f32; 3]>, normals: Vec<[f32; 3]>, uvs: Vec<[f32; 2]>, slots: Vec<u32>) -> Self {
        Self { surface: Arc::new(PaintSurface::new(positions, normals, uvs, slots)), prepared: Vec::new() }
    }

    fn prepared(&mut self, slot: Option<u32>, size: (u32, u32)) -> Arc<StepSurface> {
        let known = self.prepared.iter().position(|known| (known.slot, known.size) == (slot, size));
        let surface = known.map_or_else(|| Arc::new(StepSurface::on(self.surface.clone(), slot, size, (1, 1))), |at| self.prepared.remove(at));
        self.prepared.insert(0, surface.clone());
        self.prepared.truncate(MOST_PREPARED);
        surface
    }

    /// Paints the runs each on their own, on a texture of `size` for the faces with the material `slot`, and gives for each run what
    /// its paints come out as. All strokes of a run are mixed with each other. The planes only tell what pictures are read as.
    pub fn paint(&mut self, runs: &[StrokeRun], slot: Option<u32>, size: (u32, u32)) -> Vec<Vec<PaintAmounts>> {
        let surface = self.prepared(slot, size);
        let runs = PlannedRun::all(runs);
        let kinds: Vec<_> = runs.iter().map(kinds_of).collect();
        let strokes: Vec<(&PlannedRun, &Stroke)> = runs.iter().flat_map(|run| run.run.strokes.iter().map(move |stroke| (run, stroke))).collect();
        let run_of: Vec<usize> = runs.iter().enumerate().flat_map(|(at, run)| run.run.strokes.iter().map(move |_| at)).collect();
        let mut mixed: BTreeMap<(usize, usize, u32), Mixed> = BTreeMap::new();
        let mut first = 0;
        while first < strokes.len() {
            let work = StrokeWork::new(&surface, &strokes[first..]);
            parallel_for(THREADS_AT_WORK, 1, |_, _| work.do_all());
            let (count, painted) = work.finish();
            let mut tiles: BTreeMap<(usize, usize, u32), Vec<&TileAmounts>> = BTreeMap::new();
            for share in &painted {
                let run = run_of[first + share.stroke];
                for (at, kind) in kinds[run].0.iter().enumerate() {
                    for (tile, amounts) in &share.passes[kind.pass] {
                        tiles.entry((run, at, *tile)).or_default().push(amounts);
                    }
                }
            }
            let tiles: Vec<_> = tiles.into_iter().map(|(key, laid)| (key, laid, Mutex::new(mixed.remove(&key)))).collect();
            parallel_for(tiles.len(), 1, |from, to| {
                for ((run, at, _), laid, mixed) in &tiles[from..to] {
                    let kind = &kinds[*run].0[*at];
                    let mut mixed = mixed.lock().unwrap_or_else(PoisonError::into_inner);
                    let mixed = mixed.get_or_insert_with(|| Mixed::blank(kind.plane.is_some()));
                    laid.iter().for_each(|painted| mixed.lay(painted, kind.opacity));
                }
            });
            mixed.extend(tiles.into_iter().filter_map(|(key, _, mixed)| Some((key, mixed.into_inner().unwrap_or_else(PoisonError::into_inner)?))));
            first += count;
        }
        let mut found: Vec<Vec<RunAmounts>> = kinds.iter().map(|(kinds, _)| kinds.iter().map(|kind| RunAmounts::blank(kind.plane)).collect()).collect();
        for ((run, at, tile), mixed) in mixed {
            found[run][at].add(&mixed, tile, size);
        }
        let by_paint = |(mut found, (_, places)): (Vec<RunAmounts>, &(Vec<Kind>, Vec<usize>))| {
            let paint = |(at, kind): (usize, &usize)| match places.iter().position(|other| other == kind) {
                Some(first) if first < at => PaintAmounts::LikeThatOf(first),
                _ => PaintAmounts::Own(std::mem::replace(&mut found[*kind], RunAmounts::blank(None))),
            };
            places.iter().enumerate().map(paint).collect()
        };
        found.into_iter().zip(&kinds).map(by_paint).collect()
    }
}

impl RunAmounts {
    fn blank(plane: Option<&LayerPlane>) -> Self {
        let components = plane.map_or(0, |plane| if is_gray(plane) { 1 } else { 3 });
        Self { texels: Vec::new(), amounts: Vec::new(), components, colors: Vec::new() }
    }

    fn add(&mut self, mixed: &Mixed, tile: u32, (width, height): (u32, u32)) {
        let columns = width.div_ceil(1 << DIRTY_TILE_SHIFT);
        let (left, top) = ((tile % columns) << DIRTY_TILE_SHIFT, (tile / columns) << DIRTY_TILE_SHIFT);
        for (at, &amount) in mixed.amounts.iter().enumerate().filter(|(_, amount)| **amount > 0.0) {
            let (x, y) = (left + (at as u32 & ((1 << DIRTY_TILE_SHIFT) - 1)), top + (at as u32 >> DIRTY_TILE_SHIFT));
            self.texels.push((height - 1 - y) * width + x);
            self.amounts.push(amount);
            if let Some(colors) = &mixed.colors {
                self.colors.extend_from_slice(&colors[at][..self.components]);
            }
        }
    }
}

#[cfg(test)]
#[path = "stroke_amounts_tests.rs"]
mod tests;
