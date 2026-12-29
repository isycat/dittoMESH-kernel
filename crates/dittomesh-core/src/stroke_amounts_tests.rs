use super::super::tests::{brush, line};
use super::*;
use crate::strokes::{StoredValues, StrokePaint};

const SIZE: u32 = 128;

/// A square whose texture lies flat on it.
pub(super) fn model() -> StrokeModel {
    let corners = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    StrokeModel::new(corners.map(|[u, v]| [u, v, 0.0]).to_vec(), vec![[0.0, 0.0, 1.0]; 6], corners.to_vec(), vec![0; 2])
}

fn paint(plane: LayerPlane, opacity: f32) -> StrokePaint {
    StrokePaint { plane, opacity, source: PaintSource::Color([1.0; 3]) }
}

fn run(paints: Vec<StrokePaint>, opacity: f32, heights: &[f32]) -> StrokeRun {
    StrokeRun { brush: brush(0.1), erases: false, opacity, paints, strokes: heights.iter().map(|&v| line(v)).collect() }
}

fn own(painted: &PaintAmounts) -> &RunAmounts {
    match painted {
        PaintAmounts::Own(amounts) => amounts,
        PaintAmounts::LikeThatOf(_) => panic!(),
    }
}

fn at(amounts: &RunAmounts, x: u32, row: u32) -> f32 {
    amounts.texels.iter().position(|&texel| texel == row * SIZE + x).map_or(0.0, |place| amounts.amounts[place])
}

#[test]
fn strokes_of_a_run_are_mixed_with_their_opacity() {
    let runs = [run(vec![paint(LayerPlane::Roughness, 0.5)], 0.5, &[0.75, 0.75]), run(vec![paint(LayerPlane::Roughness, 1.0)], 1.0, &[0.25])];
    let painted = model().paint(&runs, None, (SIZE, SIZE));
    let (twice, once) = (own(&painted[0][0]), own(&painted[1][0]));
    // The row at the top is the first one.
    assert!((at(twice, 64, 32) - (1.0 - 0.75 * 0.75)).abs() < 1e-4 && at(twice, 64, 96) == 0.0);
    assert!((at(once, 64, 96) - 1.0).abs() < 1e-4 && at(once, 64, 32) == 0.0);
    assert!(twice.amounts.iter().all(|&amount| amount > 0.0) && twice.components == 0);
}

#[test]
fn paints_with_the_same_opacity_share_their_amounts() {
    let paints = vec![paint(LayerPlane::Roughness, 1.0), paint(LayerPlane::Height, 0.5), paint(LayerPlane::BaseColor, 1.0)];
    let painted = model().paint(&[run(paints, 1.0, &[0.5])], None, (SIZE, SIZE));
    let [full, half, PaintAmounts::LikeThatOf(0)] = &painted[0][..] else { panic!() };
    assert!((at(own(half), 64, 63) - 0.5 * at(own(full), 64, 63)).abs() < 1e-6);
}

#[test]
fn a_stamped_picture_gives_its_colors() {
    let picture = Arc::new(StrokePicture { width: 1, height: 1, components: 3, srgb: false, values: StoredValues::Float(vec![0.25, 0.5, 0.75]) });
    let of = |plane: LayerPlane| StrokePaint { plane, opacity: 1.0, source: PaintSource::Picture { picture: picture.clone(), gain: 1.0, bias: 0.0 } };
    let paints = vec![of(LayerPlane::BaseColor), paint(LayerPlane::Roughness, 1.0), of(LayerPlane::Height)];
    let painted = model().paint(&[run(paints, 1.0, &[0.5])], None, (SIZE, SIZE));
    let [color, plain, height] = [0, 1, 2].map(|paint| own(&painted[0][paint]));
    assert_eq!((color.components, plain.components, height.components), (3, 0, 1));
    let middle = color.texels.iter().position(|&texel| texel == 63 * SIZE + 64).unwrap();
    assert_eq!(color.colors[middle * 3..][..3], [0.25, 0.5, 0.75]);
    assert!((height.colors[0] - 0.5).abs() < 1e-6);
    assert!((at(plain, 64, 63) - color.amounts[middle]).abs() < 1e-6);
}

#[test]
fn a_run_of_strokes_paints_what_it_paints_on_a_layer() {
    let run = run(vec![paint(LayerPlane::BaseColor, 0.7)], 1.0, &[0.5, 0.52, 0.8]);
    let mut model = model();
    let amounts = model.paint(std::slice::from_ref(&run), None, (SIZE, SIZE));
    let content = model.prepared(None, (SIZE, SIZE)).paint(std::slice::from_ref(&run), false);
    let texels = content.alpha.to_texture();
    for (&texel, &amount) in own(&amounts[0][0]).texels.iter().zip(&own(&amounts[0][0]).amounts) {
        let there = (SIZE - 1 - texel / SIZE) * SIZE + texel % SIZE;
        assert_eq!(texels.data[there as usize][0], amount);
    }
}
