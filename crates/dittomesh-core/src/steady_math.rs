//! Sine, arcsine, logarithm and power that give the same bits on every platform.
//!
//! The standard library asks the C library of the platform for them, and those differ in the last digits. Only sums,
//! products, quotients and square roots are used here, which IEEE 754 defines exactly.

use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, LN_2, PI};

/// x + x³ (…) for the sum of `terms` in x², from the first to the last.
fn series(x: f64, terms: &[f64]) -> f64 {
    let square = x * x;
    terms.iter().rev().fold(0.0, |sum, term| sum * square + term)
}

const SINE: [f64; 8] = [
    1.0,
    -1.0 / 6.0,
    1.0 / 120.0,
    -1.0 / 5040.0,
    1.0 / 362_880.0,
    -1.0 / 39_916_800.0,
    1.0 / 6_227_020_800.0,
    -1.0 / 1_307_674_368_000.0,
];
const COSINE: [f64; 8] =
    [1.0, -0.5, 1.0 / 24.0, -1.0 / 720.0, 1.0 / 40_320.0, -1.0 / 3_628_800.0, 1.0 / 479_001_600.0, -1.0 / 87_178_291_200.0];

/// The sine and the cosine of an angle.
pub(crate) fn sin_cos(angle: f32) -> (f32, f32) {
    let angle = f64::from(angle);
    if !angle.is_finite() {
        return (f32::NAN, f32::NAN);
    }
    let quarters = (angle / FRAC_PI_2).round();
    let rest = angle - quarters * FRAC_PI_2;
    let (sin, cos) = (rest * series(rest, &SINE), series(rest, &COSINE));
    let (sin, cos) = match quarters.rem_euclid(4.0) as u32 {
        0 => (sin, cos),
        1 => (cos, -sin),
        2 => (-sin, -cos),
        _ => (-cos, sin),
    };
    (sin as f32, cos as f32)
}

pub(crate) fn cos(angle: f32) -> f32 {
    sin_cos(angle).1
}

fn arctangent(x: f64) -> f64 {
    // Halving the angle twice leaves an argument below 0.2.
    let half = |x: f64| x / (1.0 + (1.0 + x * x).sqrt());
    let small = half(half(x));
    let terms: [f64; 14] = std::array::from_fn(|k| if k % 2 == 0 { 1.0 } else { -1.0 } / (2 * k + 1) as f64);
    4.0 * small * series(small, &terms)
}

/// The arcsine of a number from 0 to 1.
pub(crate) fn asin(x: f32) -> f32 {
    let x = f64::from(x).clamp(0.0, 1.0);
    let other = (1.0 - x * x).sqrt();
    let angle = if x < other { arctangent(x / other) } else { 2.0 * FRAC_PI_4 - arctangent(other / x) };
    angle as f32
}

fn logarithm(x: f64) -> f64 {
    // x = m 2ᵉ with m between √½ and √2.
    let bits = x.to_bits();
    let mut exponent = (bits >> 52) as i64 - 1023;
    let mut m = f64::from_bits(bits & 0x000f_ffff_ffff_ffff | 1023 << 52);
    if m > std::f64::consts::SQRT_2 {
        m *= 0.5;
        exponent += 1;
    }
    let part = (m - 1.0) / (m + 1.0);
    let terms: [f64; 12] = std::array::from_fn(|k| 1.0 / (2 * k + 1) as f64);
    2.0 * part * series(part, &terms) + exponent as f64 * LN_2
}

/// The natural logarithm of a positive number.
pub(crate) fn ln(x: f32) -> f32 {
    if x > 0.0 { logarithm(f64::from(x)) as f32 } else { f32::NEG_INFINITY }
}

/// The logarithm to the base 2 of a positive number.
pub(crate) fn log2(x: f32) -> f32 {
    if x > 0.0 { (logarithm(f64::from(x)) / LN_2) as f32 } else { f32::NEG_INFINITY }
}

/// `x` to the power of `y`, for positive `x`.
fn power(x: f64, y: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    let exponent = logarithm(x) * y;
    let twos = (exponent / LN_2).round();
    let rest = exponent - twos * LN_2;
    let (mut sum, mut term) = (1.0, 1.0);
    for k in 1..16 {
        term *= rest / f64::from(k);
        sum += term;
    }
    sum * f64::from_bits(((twos as i64 + 1023).clamp(1, 2046) as u64) << 52)
}

/// Linear light for a value that is stored in sRGB.
pub(crate) fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { power((f64::from(c) + 0.055) / 1.055, 2.4) as f32 }
}

pub(crate) const HALF_TURN: f32 = PI as f32;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_functions_agree_with_those_of_the_platform() {
        for i in 0..=2000 {
            let x = i as f32 / 2000.0;
            let angle = (x - 0.5) * 40.0;
            assert!((sin_cos(angle).0 - angle.sin()).abs() < 2e-7, "sin {angle}");
            assert!((cos(angle) - angle.cos()).abs() < 2e-7, "cos {angle}");
            assert!((asin(x) - x.asin()).abs() < 3e-7, "asin {x}");
            let y = x * 9.0 + 1e-3;
            assert!((ln(y) - y.ln()).abs() < 1e-6, "ln {y}");
            assert!((log2(y) - y.log2()).abs() < 1e-6, "log2 {y}");
            assert!((srgb_to_linear(x) - crate::material_graph::srgb_to_linear(x)).abs() < 3e-7, "sRGB {x}");
        }
    }

    #[test]
    fn some_results_are_known_to_the_last_bit() {
        // The same numbers have to come out in the browser and on every desktop.
        let bits = [sin_cos(1.0).0, cos(1.0), asin(0.3), ln(0.7), log2(5.0), srgb_to_linear(0.5)].map(f32::to_bits);
        let right = [0.841_470_984_807_896_5_f64, 0.540_302_305_868_139_8, 0.304_692_654_015_397_5, -0.356_674_943_938_732_4, 2.321_928_094_887_362_4, 0.214_041_140_482_232_55];
        // The arguments are rounded to 32 bits first, so the last digit may differ from the exact result by one.
        for (bits, right) in bits.into_iter().zip(right) {
            assert!(bits.abs_diff((right as f32).to_bits()) <= 1, "{right}");
        }
    }
}
