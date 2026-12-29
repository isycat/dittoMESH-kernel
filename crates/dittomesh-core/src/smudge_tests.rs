use super::super::super::tests::brush;
use super::super::tests::model;
use super::*;
use crate::strokes::{StrokeBrush, StrokeView};

const SIZE: u32 = 128;
const TEXELS: usize = (SIZE * SIZE) as usize;

/// A square of paint in the left half of the texture, whose color rises to the right.
struct Picture {
    values: Vec<f32>,
    coverage: Vec<f32>,
}

impl Picture {
    fn new() -> Self {
        let has = |texel: usize| (20..50).contains(&(texel % SIZE as usize)) && (40..88).contains(&(texel / SIZE as usize));
        let color = |texel: usize| if has(texel) { [(texel % SIZE as usize) as f32 / SIZE as f32, 0.5] } else { [0.0; 2] };
        Self { values: (0..TEXELS).flat_map(color).collect(), coverage: (0..TEXELS).map(|texel| f32::from(u8::from(has(texel)))).collect() }
    }

    fn canvas(&mut self) -> Canvas<'_> {
        Canvas { components: 2, values: &mut self.values, coverage: &mut self.coverage }
    }

    fn at(&self, column: usize, row: usize) -> f32 {
        self.coverage[row * SIZE as usize + column]
    }
}

fn stroke(from: f32, to: f32, view: Option<StrokeView>) -> Stroke {
    Stroke { points: vec![[from, 0.5, 0.0], [to, 0.5, 1.0]], pressure: Vec::new(), view, seed: 1 }
}

fn run(opacity: f32, strokes: Vec<Stroke>) -> StrokeRun {
    StrokeRun { brush: StrokeBrush { spacing: 0.05, ..brush(0.2) }, erases: false, opacity, paints: Vec::new(), strokes }
}

/// How far each texel is from the edge, as if all of them were on one island.
fn clear() -> Vec<u8> {
    let from_edge = |at: usize| (at % SIZE as usize).min(SIZE as usize - 1 - at % SIZE as usize);
    (0..TEXELS).map(|texel| (from_edge(texel).min(from_edge(texel / SIZE as usize)) + 1).min(127) as u8).collect()
}

fn smudged(runs: &[StrokeRun]) -> Picture {
    let mut picture = Picture::new();
    let sources: Vec<u32> = (0..TEXELS as u32).collect();
    model().smudge(runs, None, (SIZE, SIZE), Gaps { sources: &sources, clear: &clear() }, &mut [picture.canvas()]);
    picture
}

/// Shows the square from the front, from edge to edge.
fn front() -> StrokeView {
    let view = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.5, -0.5, -2.0, 1.0];
    let projection = [2.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, -0.2, 0.0, 0.0, 0.0, -1.0, 1.0];
    StrokeView { view, projection, mirror: None }
}

#[test]
fn paint_is_dragged_along_with_the_brush() {
    let (before, after) = (Picture::new(), smudged(&[run(1.0, vec![stroke(0.3, 0.7, None)])]));
    assert!(before.at(60, 63) == 0.0 && after.at(60, 63) > 0.5);
    // Beside the way and beyond its end everything stays.
    assert!(after.at(60, 90) == 0.0 && after.at(110, 63) == 0.0 && after.at(30, 45) == 1.0);
    // The bare surface is dragged in too, and a single stamp has nothing to drag.
    assert!(smudged(&[run(1.0, vec![stroke(0.7, 0.3, None)])]).at(45, 63) < 0.5);
    assert_eq!(smudged(&[run(1.0, vec![stroke(0.4, 0.4, None)])]).coverage, before.coverage);
}

#[test]
fn a_view_from_the_front_drags_like_the_flat_texture() {
    let flat = smudged(&[run(1.0, vec![stroke(0.3, 0.7, None)])]);
    let seen = |spacing: f32| {
        let laid = StrokeBrush { laying: TipLaying::View, spacing, ..brush(0.2) };
        smudged(&[StrokeRun { brush: laid, ..run(1.0, vec![stroke(0.3, 0.7, Some(front()))]) }])
    };
    let largest = |one: &[f32], other: &[f32]| one.iter().zip(other).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    assert!(largest(&flat.coverage, &seen(0.05).coverage) < 0.02);
    // Stamps that are too far apart for the short way find their paint by looking at the model.
    let flat = smudged(&[StrokeRun { brush: StrokeBrush { spacing: 0.5, ..brush(0.2) }, ..run(1.0, vec![stroke(0.3, 0.7, None)]) }]);
    assert!(largest(&flat.coverage, &seen(0.5).coverage) < 0.02);
}

#[test]
fn opacity_counts_against_what_was_before_each_stroke() {
    let strokes = || vec![stroke(0.3, 0.5, None), stroke(0.5, 0.7, None)];
    let (full, half) = (smudged(&[run(1.0, strokes()[..1].to_vec())]), smudged(&[run(0.5, strokes()[..1].to_vec())]));
    assert!(full.at(56, 63) > 0.2 && (full.at(56, 63) / 2.0 - half.at(56, 63)).abs() < 1e-5);
    let together = smudged(&[run(0.5, strokes())]);
    let apart = smudged(&strokes().into_iter().map(|stroke| run(0.5, vec![stroke])).collect::<Vec<_>>());
    assert!(together.at(75, 63) > 0.01);
    assert_eq!((together.coverage, together.values), (apart.coverage, apart.values));
}

#[test]
fn texels_between_the_islands_stay_as_they_are() {
    // The right half shows the column in the middle.
    let sources: Vec<u32> = (0..TEXELS as u32).map(|texel| if texel % SIZE < 64 { texel } else { texel / SIZE * SIZE + 63 }).collect();
    let clear: Vec<u8> = (0..TEXELS).map(|texel| u8::from(sources[texel] as usize == texel)).collect();
    let mut picture = Picture::new();
    model().smudge(&[run(1.0, vec![stroke(0.3, 0.7, None)])], None, (SIZE, SIZE), Gaps { sources: &sources, clear: &clear }, &mut [picture.canvas()]);
    assert!(picture.at(60, 63) > 0.5 && picture.at(66, 63) == 0.0);
}
