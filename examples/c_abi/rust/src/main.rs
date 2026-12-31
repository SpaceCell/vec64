//! Uses a `Vec64` from a library built with a different compiler version.

use vec64::Vec64;

#[link(name = "prices")]
unsafe extern "C" {
    fn prices_new(count: usize) -> Vec64<f64>;
    safe fn prices_total(prices: &Vec64<f64>) -> f64;
}

fn main() {
    // SAFETY: the library returns a valid vector of `f64`.
    let mut prices = unsafe { prices_new(4) };

    // Use the library's memory as any other `Vec64`.
    prices[0] = 99.0;
    prices.push(250.0);
    prices.extend([101.5, 98.0]);
    prices.sort_by(f64::total_cmp);

    println!("Rust: {} prices, total {}", prices.len(), prices_total(&prices));
}
