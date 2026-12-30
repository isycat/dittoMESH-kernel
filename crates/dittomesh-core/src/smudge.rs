//! Strokes that drag along what is painted already. Each stamp but the first takes what lies where the brush came from, as far from
//! every texel as the stamp before is from this one. What earlier stamps moved is moved again.

use super::*;
use crate::pool::map_parts;
use crate::strokes::{Footprint, Landing, dot};
use std::cell::Cell;

/// One channel that is painted: some numbers for each texel, and how much of it is covered. The row at v = 1 comes first.
pub struct Canvas<'a> {
    pub components: usize,
    pub values: &'a mut [f32],
    pub coverage: &'a mut [f32],
}

/// What the texels between the UV islands show, also with the row at v = 1 first.
#[derive(Clone, Copy)]
pub struct Gaps<'a> {
    /// For each texel the one that it shows, which is itself on an island.
    pub sources: &'a [u32],
    /// How far one can go from each texel across and up or down without getting to one that shows another, or over the edge.
    pub clear: &'a [u8],
}

/// A texel that a stamp changes, how much it does so, and where the paint comes from.
#[derive(Clone, Copy)]
struct Moved {
    texel: u32,
    from: u32,
    amount: f32,
}

/// Up to so many texels away the surface counts as flat, which is much faster.
const SHORT: f32 = 8.0;
/// A surface that is seen from the side would otherwise be endlessly long.
const LEAST_FACING: f32 = 0.05;
/// So many strokes look for their stamps at once.
const STROKES_AT_ONCE: usize = 64;
/// Texels that are found before they are moved, over all threads.
const MOST_WAITING: usize = 1 << 22;
/// So many stamps look for their texels in one piece.
const DRAGS_AT_ONCE: usize = 4;

/// The way of the brush from one stamp to the next.
struct Drag<'a> {
    stroke: usize,
    ground: &'a Ground<'a>,
    stamp: Stamp,
    /// In the view, or on the texture for stamps that lie flat on it.
    way: [f32; 2],
    back_in_view: [f32; 3],
}

/// Finds the paint for the texels of a stamp.
struct Finder<'a> {
    surface: &'a StepSurface,
    gaps: Gaps<'a>,
    /// The triangle that was seen last. The next one is often the same.
    last_seen: Cell<Option<usize>>,
}

fn rounded(number: f32) -> i32 {
    (number + 0.5).floor() as i32
}

impl<'a> Drag<'a> {
    fn between(ground: &'a Ground<'a>, stroke: usize, last: &Stamp, next: &Stamp) -> Self {
        let way = if next.laying == TipLaying::Texture {
            [next.center[0] - last.center[0], next.center[1] - last.center[1]]
        } else {
            let ends = ground.seen_at(last.center).zip(ground.seen_at(next.center));
            ends.map_or([0.0; 2], |(from, to)| [to[0] - from[0], to[1] - from[1]])
        };
        let [right, up, _] = ground.axes();
        let back_in_view = std::array::from_fn(|k| right[k] * -way[0] + up[k] * -way[1]);
        Self { stroke, ground, stamp: *next, way, back_in_view }
    }
}

impl Finder<'_> {
    fn size(&self) -> (i32, i32) {
        (self.surface.size.0 as i32, self.surface.size.1 as i32)
    }

    /// The texture repeats outside of its square.
    #[inline]
    fn at(&self, x: i32, y: i32) -> usize {
        let (w, h) = self.size();
        let wx = if x >= 0 && x < w { x } else { x.rem_euclid(w) };
        let wy = if y >= 0 && y < h { y } else { y.rem_euclid(h) };
        (wy * w + wx) as usize
    }

    fn is_on_island(&self, texel: usize) -> bool {
        self.gaps.sources[texel] as usize == texel
    }

    /// Which texel moves to this one. It is the same one where there is nothing that could.
    fn source(&self, drag: &Drag, texel: usize, column: i32, row: i32, on: &Landing) -> usize {
        // Those between the islands follow at the end.
        if !self.is_on_island(texel) {
            return texel;
        }
        let (w, h) = self.size();
        if drag.stamp.laying == TipLaying::Texture {
            return self.on_texture(column, row, -drag.way[0] * w as f32, drag.way[1] * h as f32);
        }
        // Back on the surface, along the plane of the triangle.
        let scale = drag.ground.view_width_at(on.place);
        let back = drag.back_in_view.map(|k| k * scale);
        let eye = drag.ground.towards_eye(on.place);
        let facing = dot(eye, on.normal);
        let deep = dot(back, on.normal) / if facing.abs() < LEAST_FACING { LEAST_FACING } else { facing };
        let back = std::array::from_fn(|k| back[k] - eye[k] * deep);
        let (right, down) = (dot(back, on.per_across), -dot(back, on.per_up));
        let near = if right.abs() <= SHORT && down.abs() <= SHORT {
            self.on_island(texel, column, row, right, down)
        } else {
            None
        };
        near.or_else(|| self.seen_from(drag, on.place)).unwrap_or(texel)
    }

    fn is_clear(&self, texel: usize, across: i32, below: i32) -> bool {
        across.abs().max(below.abs()) < i32::from(self.gaps.clear[texel])
    }

    fn on_texture(&self, column: i32, row: i32, right: f32, down: f32) -> usize {
        let (across, below) = (rounded(right), rounded(down));
        let found = self.at(column.saturating_add(across), row.saturating_add(below));
        self.gaps.sources[found] as usize
    }

    /// The texel that is so far away, or none if the way there leaves the UV island.
    fn on_island(&self, texel: usize, column: i32, row: i32, right: f32, down: f32) -> Option<usize> {
        let (across, below, w) = (rounded(right), rounded(down), self.size().0);
        if self.is_clear(texel, across, below) {
            return Some((texel as i32 + below * w + across) as usize);
        }
        let steps = across.abs().max(below.abs());
        let part = |whole: i32, step: i32| rounded(whole as f32 * step as f32 / steps as f32);
        let mut way = (1..steps).map(|step| self.at(column + part(across, step), row + part(below, step)));
        let found = self.at(column + across, row + below);
        (way.all(|between| self.is_on_island(between)) && self.is_on_island(found)).then_some(found)
    }

    /// The texel that is seen as far from a place as the brush has moved.
    fn seen_from(&self, drag: &Drag, place: [f32; 3]) -> Option<usize> {
        let [x, y] = drag.ground.seen_at(place)?;
        let hit = drag.ground.first_met([x - drag.way[0], y - drag.way[1]], self.last_seen.get())?;
        self.last_seen.set(Some(hit.triangle));
        let model = &self.surface.surface;
        if self.surface.slot.is_some_and(|wanted| wanted != model.slots[hit.triangle]) {
            return None;
        }
        let ((w, h), uv) = (self.size(), model.uv_at(&hit));
        let found = self.at((uv[0] * w as f32) as i32, ((1.0 - uv[1]) * h as f32) as i32);
        Some(self.gaps.sources[found] as usize)
    }
}

/// A canvas while paint is dragged over it.
struct Dragged<'c, 'a> {
    canvas: &'c mut Canvas<'a>,
    /// How the texels that a stroke changes were before it, if it isn't fully opaque.
    before: Option<Before>,
    /// The colors of a stamp's texels, each with its coverage last.
    taken: Vec<f32>,
}

struct Before {
    is_kept: Vec<bool>,
    texels: Vec<u32>,
    numbers: Vec<f32>,
}

/// Goes from what is on a texel to other `numbers`, the coverage last, as far as `amount` says. Nothing covered takes paint away.
#[inline]
fn approach(values: &mut [f32], coverage: &mut f32, numbers: &[f32], amount: f32) {
    let (old, new) = (*coverage * (1.0 - amount), numbers[values.len()] * amount);
    let both = old + new;
    *coverage = both;
    if both > 0.0 {
        values.iter_mut().zip(numbers).for_each(|(value, number)| *value = (*value * old + number * new) / both);
    }
}

impl<'c, 'a> Dragged<'c, 'a> {
    fn new(canvas: &'c mut Canvas<'a>) -> Self {
        Self { canvas, before: None, taken: Vec::new() }
    }

    /// Goes on with strokes that show as much as `opacity`.
    fn begin(&mut self, opacity: f32) {
        let count = self.canvas.coverage.len();
        if opacity < 1.0 && self.before.is_none() {
            self.before = Some(Before { is_kept: vec![false; count], texels: Vec::new(), numbers: Vec::new() });
        }
    }

    /// Takes everything from its source before anything changes.
    fn drag(&mut self, moved: &[Moved], opacity: f32) {
        let Canvas { components, values, coverage } = &mut *self.canvas;
        let of = |texel: u32| texel as usize * *components..(texel as usize + 1) * *components;
        self.taken.clear();
        self.taken.reserve(moved.len() * (*components + 1));
        for Moved { from, .. } in moved {
            self.taken.extend_from_slice(&values[of(*from)]);
            self.taken.push(coverage[*from as usize]);
        }
        if let Some(before) = self.before.as_mut().filter(|_| opacity < 1.0) {
            for &Moved { texel, .. } in moved {
                if !std::mem::replace(&mut before.is_kept[texel as usize], true) {
                    before.texels.push(texel);
                    before.numbers.extend_from_slice(&values[of(texel)]);
                    before.numbers.push(coverage[texel as usize]);
                }
            }
        }
        for (&Moved { texel, amount, .. }, numbers) in moved.iter().zip(self.taken.chunks_exact(*components + 1)) {
            approach(&mut values[of(texel)], &mut coverage[texel as usize], numbers, amount);
        }
    }

    /// Takes back a part of what the stroke changed.
    fn end_stroke(&mut self, opacity: f32) {
        let Some(before) = &mut self.before else { return };
        let Canvas { components, values, coverage } = &mut *self.canvas;
        for (texel, numbers) in before.texels.drain(..).zip(before.numbers.chunks_exact(*components + 1)) {
            let at = texel as usize;
            approach(&mut values[at * *components..][..*components], &mut coverage[at], numbers, 1.0 - opacity);
            before.is_kept[at] = false;
        }
        before.numbers.clear();
    }
}

impl StrokeModel {
    /// Drags the paint on the canvases along with the strokes of `runs`, one after the other. The canvases have the given `size` and
    /// the runs' paints don't count.
    pub fn smudge(&mut self, runs: &[StrokeRun], slot: Option<u32>, size: (u32, u32), gaps: Gaps, canvases: &mut [Canvas]) {
        let surface = self.prepared(slot, size);
        let footprints = Mutex::new(Vec::new());
        let dragged: Vec<_> = canvases.iter_mut().map(|canvas| Mutex::new(Dragged::new(canvas))).collect();
        let on_all = |act: &(dyn Fn(&mut Dragged) + Sync)| {
            parallel_for(dragged.len(), 1, |from, to| dragged[from..to].iter().for_each(|one| act(&mut one.lock().unwrap_or_else(PoisonError::into_inner))));
        };
        for run in &PlannedRun::all(runs) {
            let opacity = run.run.opacity;
            on_all(&|canvas| canvas.begin(opacity));
            for strokes in run.run.strokes.chunks(STROKES_AT_ONCE) {
                let grounds: Vec<Vec<Ground>> = strokes.iter().map(|stroke| surface.grounds(stroke)).collect();
                let drags = map_parts(strokes.len(), 1, |part| part.flat_map(|at| drags_of(run.run, &strokes[at], at, &grounds[at])).collect());
                let mut next = 0;
                let mut together = STROKES_AT_ONCE;
                while next < drags.len() {
                    let some = &drags[next..drags.len().min(next + together)];
                    let moved = map_parts(some.len(), DRAGS_AT_ONCE, |part| {
                        let known = footprints.lock().unwrap_or_else(PoisonError::into_inner).pop();
                        let mut footprint = known.unwrap_or_else(|| Footprint::new(&surface.owned, size));
                        let finder = Finder { surface: &surface, gaps, last_seen: Cell::new(None) };
                        let culling = |drag: &Drag| run.run.brush.culling_cosine().filter(|_| strokes[drag.stroke].view.is_some());
                        let moved = some[part].iter().map(|drag| finder.moved_by(drag, &run.tip, culling(drag), &mut footprint)).collect();
                        footprints.lock().unwrap_or_else(PoisonError::into_inner).push(footprint);
                        moved
                    });
                    next += some.len();
                    on_all(&|canvas| {
                        for (at, moved) in moved.iter().enumerate() {
                            canvas.drag(moved, opacity);
                            let is_last = drags.get(next - some.len() + at + 1).is_none_or(|after| after.stroke != some[at].stroke);
                            if is_last && opacity < 1.0 {
                                canvas.end_stroke(opacity);
                            }
                        }
                    });
                    let each = moved.iter().map(Vec::len).sum::<usize>() / some.len() + 1;
                    together = (MOST_WAITING / each).clamp(1, some.len() * 4);
                }
            }
        }
    }
}

/// The ways between the stamps of a stroke, on each of the `grounds` on its own.
fn drags_of<'a>(run: &StrokeRun, stroke: &Stroke, at: usize, grounds: &'a [Ground<'a>]) -> Vec<Drag<'a>> {
    let on_ground = |ground: &'a Ground<'a>| {
        let mut stamps = Vec::new();
        stamps_of(ground, &run.brush, stroke, |stamp| stamps.push(stamp));
        stamps.windows(2).map(|pair| Drag::between(ground, at, &pair[0], &pair[1])).collect::<Vec<_>>()
    };
    grounds.iter().flat_map(on_ground).collect()
}

impl Finder<'_> {
    fn moved_by(&self, drag: &Drag, tip: &TipShape, culling: Option<f32>, footprint: &mut Footprint) -> Vec<Moved> {
        let mut moved = Vec::new();
        let (w, h) = self.surface.size;
        footprint.each(&drag.stamp, tip, culling, |(x, y), amount, landing| {
            let row = h as usize - 1 - y;
            let texel = row * w as usize + x;
            let from = self.source(drag, texel, x as i32, row as i32, landing);
            if from != texel {
                moved.push(Moved { texel: texel as u32, from: from as u32, amount });
            }
        });
        moved
    }
}

#[cfg(test)]
#[path = "smudge_tests.rs"]
mod tests;
