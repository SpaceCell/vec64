//! Rust library that shares a `Vec64` with programs in other languages.

use vec64::Vec64;

/// Creates `count` prices.
#[unsafe(no_mangle)]
pub extern "C" fn prices_new(count: usize) -> Vec64<f64> {
    (0..count).map(|i| 100.0 + i as f64 * 0.5).collect()
}

/// Returns the sum of the prices.
#[unsafe(no_mangle)]
pub extern "C" fn prices_total(prices: &Vec64<f64>) -> f64 {
    prices.iter().sum()
}
