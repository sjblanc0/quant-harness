//! A custom layer: the level of each symbol's series, from a Kalman filter.
//!
//!     rustup target add wasm32-unknown-unknown
//!     rustc --target wasm32-unknown-unknown --crate-type cdylib -O -C strip=debuginfo kalman.rs -o kalman.wasm
//!
//! In a script, with `kalman = Path("kalman.wasm")` in `training.py`:
//!
//!     from training import kalman
//!     level = kalman(price, noise, history=60)
//!
//! `price` is the series, and `noise` is how much of a change is noise, relative to a real move.

/// Memory for the input. The runner calls this once before every `run`.
#[no_mangle]
pub extern "C" fn alloc(bytes: usize) -> *mut f64 {
    Vec::leak(vec![0.0; bytes / 8]).as_mut_ptr()
}

/// The input has one number for each symbol, bar and input, in this order, with the oldest bar
/// first. The result has one number for each symbol. A missing value is NaN.
#[no_mangle]
pub unsafe extern "C" fn run(
    input: *const f64,
    symbols: usize,
    bars: usize,
    inputs: usize,
) -> *const f64 {
    let values = std::slice::from_raw_parts(input, symbols * bars * inputs);
    let levels: Vec<f64> = values.chunks(bars * inputs).map(|own| level(own, inputs)).collect();
    levels.leak().as_ptr()
}

fn level(own: &[f64], inputs: usize) -> f64 {
    let (mut level, mut doubt) = (f64::NAN, 1.0);
    for bar in own.chunks(inputs) {
        let (price, noise) = (bar[0], bar[1]);
        if price.is_nan() || noise.is_nan() {
            continue;
        }
        if level.is_nan() {
            level = price;
            continue;
        }
        doubt += 1.0;
        let gain = doubt / (doubt + noise);
        level += gain * (price - level);
        doubt *= 1.0 - gain;
    }
    level
}
