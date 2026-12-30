//! Short versions of the functions that the networks need. The standard ones are longer and do not run on vectors.

use std::f32::consts::{FRAC_1_SQRT_2, FRAC_2_PI, LN_2, LOG2_E};

#[inline(always)]
pub fn fma(a: f32, b: f32, c: f32) -> f32 {
    // Without the instruction, `mul_add` is a slow library call.
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) { a.mul_add(b, c) } else { a * b + c }
}

/// Relative error below 3e-7 for |x| < 87, flat outside.
#[inline(always)]
pub fn exp(x: f32) -> f32 {
    let x = x.clamp(-87.0, 87.0);
    let n = (x * LOG2_E).round_ties_even();
    let r = fma(n, -(LN_2 - 0.693_359_4), fma(n, -0.693_359_4, x)); // ln 2 in two parts keeps the rest exact.
    let p = fma(r, 1.0 / 720.0, 1.0 / 120.0);
    let p = fma(p, r, 1.0 / 24.0);
    let p = fma(p, r, 1.0 / 6.0);
    let p = fma(fma(fma(p, r, 0.5), r, 1.0), r, 1.0);
    p * f32::from_bits(((n as i32 + 127) as u32) << 23)
}

/// Sine and cosine for |x| up to a few thousand.
#[inline(always)]
pub fn sin_cos(x: f32) -> (f32, f32) {
    let n = (x * FRAC_2_PI).round_ties_even();
    let r = fma(n, 4.371_139e-8, fma(n, -std::f32::consts::FRAC_PI_2, x));
    let s = r * r;
    let sin = r * fma(fma(fma(fma(s, 1.0 / 362_880.0, -1.0 / 5040.0), s, 1.0 / 120.0), s, -1.0 / 6.0), s, 1.0);
    let cos = fma(fma(fma(fma(s, 1.0 / 40_320.0, -1.0 / 720.0), s, 1.0 / 24.0), s, -0.5), s, 1.0);
    let quarter = n as i32;
    let (a, b) = if quarter & 1 == 0 { (sin, cos) } else { (cos, sin) };
    let flip = |v: f32, turns: i32| f32::from_bits(v.to_bits() ^ ((turns as u32 & 2) << 30));
    (flip(a, quarter), flip(b, quarter + 1))
}

/// Natural logarithm for normal numbers above 0, with an error below 2e-7 of the larger of 1 and the result.
#[inline(always)]
pub fn ln(x: f32) -> f32 {
    // x is 2^n times m, with m between sqrt(1/2) and sqrt(2).
    let bits = x.to_bits().wrapping_sub(FRAC_1_SQRT_2.to_bits());
    let n = (bits as i32 >> 23) as f32;
    let m = f32::from_bits((bits & 0x7F_FFFF) + FRAC_1_SQRT_2.to_bits());
    let t = (m - 1.0) / (m + 1.0);
    let s = t * t;
    let p = fma(fma(fma(fma(s, 1.0 / 9.0, 1.0 / 7.0), s, 1.0 / 5.0), s, 1.0 / 3.0), s, 1.0);
    fma(n, LN_2, 2.0 * t * p)
}

/// x times the normal distribution function, with erf from Abramowitz and Stegun 7.1.26.
#[inline(always)]
pub fn gelu(x: f32) -> f32 {
    let z = (x * FRAC_1_SQRT_2).abs();
    let t = 1.0 / fma(z, 0.327_591_1, 1.0);
    let p = fma(fma(fma(fma(t, 1.061_405_4, -1.453_152), t, 1.421_413_8), t, -0.284_496_74), t, 0.254_829_6);
    let tail = 0.5 * p * t * exp(-z * z); // Share of the distribution beyond |x|.
    x * if x < 0.0 { tail } else { 1.0 - tail }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn functions_match_the_standard_library() {
        for i in -20_000..20_000 {
            let x = i as f32 * 0.004;
            assert!((exp(x) / x.exp() - 1.0).abs() < 1e-6, "exp {x}");
            let y = 1.001_f32.powi(i / 4 + 1);
            assert!((ln(y) - y.ln()).abs() < 3e-7 * y.ln().abs().max(1.0), "ln {y}");
            let (sin, cos) = sin_cos(x);
            assert!((sin - x.sin()).abs() < 1e-6 && (cos - x.cos()).abs() < 1e-6, "angle {x}");
        }
        for (x, want) in [(-3.0, -0.004_049_694), (-0.5, -0.154_268_77), (0.0, 0.0), (1.0, 0.841_344_7), (4.0, 3.999_873_3)] {
            assert!((gelu(x) - want).abs() < 1e-6, "gelu {x}: {}", gelu(x));
        }
    }
}
