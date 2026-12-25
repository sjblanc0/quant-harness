//! The normal distribution.

/// The share of a standard normal distribution below `x`.
pub fn cdf(x: f64) -> f64 {
    0.5 * libm::erfc(-x / std::f64::consts::SQRT_2)
}

/// The value with this share of a standard normal distribution below it.
pub fn inverse(share: f64) -> f64 {
    if !(share > 0.0 && share < 1.0) {
        return match share {
            0.0 => f64::NEG_INFINITY,
            1.0 => f64::INFINITY,
            _ => f64::NAN,
        };
    }
    if share > 0.5 {
        return -inverse(1.0 - share);
    }
    // Acklam's approximation is good to nine digits; two of Halley's steps give the rest.
    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383_577_518_672_69e2,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 6] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
        1.0,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 5] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
        1.0,
    ];
    let polynomial = |terms: &[f64], x: f64| terms.iter().fold(0.0, |sum, t| sum * x + t);
    let mut x = if share < 0.02425 {
        let q = (-2.0 * share.ln()).sqrt();
        polynomial(&C, q) / polynomial(&D, q)
    } else {
        let q = share - 0.5;
        q * polynomial(&A, q * q) / polynomial(&B, q * q)
    };
    for _ in 0..2 {
        let density = (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt();
        let step = (cdf(x) - share) / density;
        if step.is_finite() {
            x -= step / (1.0 + 0.5 * x * step);
        }
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_values() {
        // From Python's statistics.NormalDist.
        for (share, wanted) in WANTED {
            assert!((inverse(share) - wanted).abs() < 1e-13 * wanted.abs().max(1.0), "{share}");
            assert!((cdf(wanted) - share).abs() < 1e-15, "{share}");
        }
        assert_eq!(inverse(0.5), 0.0);
        assert_eq!(inverse(0.0), f64::NEG_INFINITY);
        assert!(inverse(1.1).is_nan());
    }

    const WANTED: [(f64, f64); 5] = [
        (1e-10, -6.361340902404057),
        (0.01, -2.3263478740408408),
        (0.3, -0.5244005127080408),
        (0.62, 0.3054807880993973),
        (0.999, 3.090232306167813),
    ];
}
