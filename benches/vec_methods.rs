//! Benchmark: `Vec64` methods with `u8`, `u64` and `String` elements.
//!
//! Every method called here is also available in `vec64` 0.5.4, which allows the
//! same source to run against both versions. In 0.5.4 `drain`, `splice` and
//! `extract_if` require nightly Rust with the `allocator_ext` feature, which can
//! be enabled with `-Zcrate-attr=feature(allocator_ext)`.
//!
//! The larger size of each type exceeds the default threshold for memory
//! mapping. Run with and without the `mmap` feature to cover both allocators.

use std::hint::black_box;

use criterion::{BatchSize, BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use vec64::Vec64;

trait Element: Clone + PartialEq + 'static {
    const NAME: &'static str;
    const SIZES: [usize; 2] = [1_000, 100_000];
    fn new(i: usize) -> Self;
    /// Selects about half of the elements, without a regular pattern.
    fn selected(&self) -> bool;
    /// Changes a number cheaply, and returns a `String` as it is.
    fn mapped(self) -> Self;
}

impl Element for u8 {
    const NAME: &'static str = "u8";
    const SIZES: [usize; 2] = [1_000, 1_000_000];
    fn new(i: usize) -> Self {
        (i.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as u8
    }
    fn selected(&self) -> bool {
        self & 1 == 0
    }
    fn mapped(self) -> Self {
        self.wrapping_add(1)
    }
}

impl Element for u64 {
    const NAME: &'static str = "u64";
    fn new(i: usize) -> Self {
        (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 8
    }
    fn selected(&self) -> bool {
        self & 1 == 0
    }
    fn mapped(self) -> Self {
        self.wrapping_add(1)
    }
}

impl Element for String {
    const NAME: &'static str = "String";
    fn new(i: usize) -> Self {
        u64::new(i).to_string()
    }
    fn selected(&self) -> bool {
        self.as_bytes()[self.len() - 1] & 1 == 0
    }
    fn mapped(self) -> Self {
        self
    }
}

fn filled<T: Element>(n: usize) -> Vec64<T> {
    let mut v = Vec64::with_capacity(n);
    for i in 0..n {
        v.push(T::new(i));
    }
    v
}

/// Measures `routine` on a freshly filled vector. Creating the input and
/// dropping the output are excluded.
fn bench<T: Element, O>(
    c: &mut Criterion,
    name: &str,
    mut routine: impl FnMut(Vec64<T>) -> O,
) {
    let mut group = c.benchmark_group(format!("{name}/{}", T::NAME));
    for n in T::SIZES {
        let source = filled::<T>(n);
        group.throughput(Throughput::Elements(n as u64));
        group.bench_function(BenchmarkId::from_parameter(n), |b| {
            b.iter_batched(|| source.clone(), |v| routine(black_box(v)), BatchSize::LargeInput)
        });
    }
    group.finish();
}

fn basics<T: Element>(c: &mut Criterion) {
    bench(c, "push_growing", |v: Vec64<T>| {
        let mut out = Vec64::new();
        for x in v {
            out.push(x);
        }
        out
    });
    bench(c, "push_reserved", |v: Vec64<T>| {
        let mut out = Vec64::with_capacity(v.len());
        for x in v {
            out.push(x);
        }
        out
    });
    bench(c, "extend_vec64", |v: Vec64<T>| {
        let mut out = Vec64::new();
        out.extend(v);
        out
    });
    bench(c, "extend_map", |v: Vec64<T>| {
        let mut out = Vec64::new();
        out.extend(v.iter().map(T::clone));
        (v, out)
    });
    bench(c, "extend_filter", |v: Vec64<T>| {
        let mut out = Vec64::new();
        out.extend(v.into_iter().filter(T::selected));
        out
    });
    bench(c, "extend_from_slice", |v: Vec64<T>| {
        let mut out = Vec64::new();
        out.extend_from_slice(&v);
        (v, out)
    });
    // Appends in short runs, where the cost of each call matters most.
    bench(c, "extend_from_slice_runs_of_8", |v: Vec64<T>| {
        let mut out = Vec64::with_capacity(v.len());
        for run in v.chunks(8) {
            out.extend_from_slice(run);
        }
        (v, out)
    });
    bench(c, "extend_from_slice_runs_of_1", |v: Vec64<T>| {
        let mut out = Vec64::with_capacity(v.len());
        for run in v.chunks(1) {
            out.extend_from_slice(run);
        }
        (v, out)
    });
    bench(c, "extend_from_slice_runs_of_64", |v: Vec64<T>| {
        let mut out = Vec64::with_capacity(v.len());
        for run in v.chunks(64) {
            out.extend_from_slice(run);
        }
        (v, out)
    });
    bench(c, "collect_vec64", |v: Vec64<T>| v.into_iter().collect::<Vec64<T>>());
    bench(c, "collect_map", |v: Vec64<T>| {
        let out: Vec64<T> = v.iter().map(T::clone).collect();
        (v, out)
    });
    bench(c, "clone", |v: Vec64<T>| {
        let out = v.clone();
        (v, out)
    });
    bench(c, "insert_middle_x100", |mut v: Vec64<T>| {
        for i in 0..100 {
            let middle = v.len() / 2;
            v.insert(middle, T::new(i));
        }
        v
    });
    bench(c, "retain", |mut v: Vec64<T>| {
        v.retain(T::selected);
        v
    });
    bench(c, "delete_range", |mut v: Vec64<T>| {
        let n = v.len();
        v.delete_range(n / 4, n / 2);
        v
    });
}

fn range_iterators<T: Element>(c: &mut Criterion) {
    bench(c, "drain_drop", |mut v: Vec64<T>| {
        let n = v.len();
        drop(v.drain(n / 4..n / 2));
        v
    });
    bench(c, "drain_for_each", |mut v: Vec64<T>| {
        v.drain(..).for_each(|x| drop(black_box(x)));
        v
    });
    bench(c, "drain_extend", |mut v: Vec64<T>| {
        let mut out = Vec64::new();
        out.extend(v.drain(..));
        (v, out)
    });
    bench(c, "drain_collect", |mut v: Vec64<T>| {
        let out: Vec64<T> = v.drain(..).collect();
        (v, out)
    });
    bench(c, "drain_map_extend", |mut v: Vec64<T>| {
        let mut out = Vec64::new();
        out.extend(v.drain(..).map(T::mapped));
        (v, out)
    });
    bench(c, "drain_extend_std_vec", |mut v: Vec64<T>| {
        let mut out: Vec<T> = Vec::new();
        out.extend(v.drain(..));
        (v, out)
    });
    bench(c, "splice_same_length", |mut v: Vec64<T>| {
        let n = v.len();
        drop(v.splice(n / 4..n / 2, (0..n / 2 - n / 4).map(T::new)));
        v
    });
    bench(c, "splice_longer", |mut v: Vec64<T>| {
        let n = v.len();
        drop(v.splice(n / 4..n / 2, (0..n / 2).map(T::new)));
        v
    });
    bench(c, "splice_extend", |mut v: Vec64<T>| {
        let mut out = Vec64::new();
        out.extend(v.splice(.., (0..10).map(T::new)));
        (v, out)
    });
    bench(c, "splice_collect", |mut v: Vec64<T>| {
        let out: Vec64<T> = v.splice(.., (0..10).map(T::new)).collect();
        (v, out)
    });
    bench(c, "extract_if_for_each", |mut v: Vec64<T>| {
        v.extract_if(.., |x| x.selected()).for_each(|x| drop(black_box(x)));
        v
    });
    bench(c, "extract_if_extend", |mut v: Vec64<T>| {
        let mut out = Vec64::new();
        out.extend(v.extract_if(.., |x| x.selected()));
        (v, out)
    });
    bench(c, "extract_if_collect", |mut v: Vec64<T>| {
        let out: Vec64<T> = v.extract_if(.., |x| x.selected()).collect();
        (v, out)
    });
}

/// Covers the methods that `basics` and `range_iterators` leave out.
fn other_methods<T: Element>(c: &mut Criterion) {
    bench(c, "pop", |mut v: Vec64<T>| {
        while let Some(x) = v.pop() {
            black_box(&x);
        }
        v
    });
    bench(c, "swap_remove", |mut v: Vec64<T>| {
        while v.len() > 1 {
            let i = v.len() / 2;
            black_box(&v.swap_remove(i));
        }
        v
    });
    bench(c, "insert_near_end", |mut v: Vec64<T>| {
        for i in 0..64 {
            let at = v.len() - 8;
            v.insert(at, T::new(i));
        }
        v
    });
    bench(c, "insert_middle", |mut v: Vec64<T>| {
        for i in 0..16 {
            let at = v.len() / 2;
            v.insert(at, T::new(i));
        }
        v
    });
    bench(c, "remove_near_end", |mut v: Vec64<T>| {
        for _ in 0..64 {
            let i = v.len() - 8;
            black_box(&v.remove(i));
        }
        v
    });
    bench(c, "remove_middle", |mut v: Vec64<T>| {
        for _ in 0..16 {
            let i = v.len() / 2;
            black_box(&v.remove(i));
        }
        v
    });
    bench(c, "truncate", |mut v: Vec64<T>| {
        let n = v.len() / 2;
        v.truncate(n);
        v
    });
    bench(c, "clear", |mut v: Vec64<T>| {
        v.clear();
        v
    });
    bench(c, "resize", |mut v: Vec64<T>| {
        let n = v.len() * 2;
        v.resize(n, T::new(3));
        v
    });
    bench(c, "resize_with", |mut v: Vec64<T>| {
        let n = v.len() * 2;
        v.resize_with(n, || T::new(3));
        v
    });
    bench(c, "reserve_unused", |mut v: Vec64<T>| {
        for _ in 0..64 {
            black_box(&mut v).reserve(0);
        }
        v
    });
    bench(c, "reserve_growing", |mut v: Vec64<T>| {
        let n = v.len();
        v.reserve(n);
        v
    });
    bench(c, "shrink_to_fit", |mut v: Vec64<T>| {
        let n = v.len() - 100;
        v.truncate(n);
        v.shrink_to_fit();
        v
    });
    bench(c, "append", |mut v: Vec64<T>| {
        let mut out = Vec64::with_capacity(v.len());
        out.append(&mut v);
        (v, out)
    });
    bench(c, "split_off", |mut v: Vec64<T>| {
        let at = v.len() / 2;
        let tail = v.split_off(at);
        (v, tail)
    });
    bench(c, "retain", |mut v: Vec64<T>| {
        v.retain(T::selected);
        v
    });
    bench(c, "dedup", |mut v: Vec64<T>| {
        v.dedup();
        v
    });
    bench(c, "extend_from_within", |mut v: Vec64<T>| {
        let n = v.len() / 2;
        v.extend_from_within(..n);
        v
    });
    bench(c, "clone", |v: Vec64<T>| {
        let out = v.clone();
        (v, out)
    });
    bench(c, "from_slice_clone", |v: Vec64<T>| {
        let out = Vec64::from_slice_clone(&v);
        (v, out)
    });
    bench(c, "from_std_vec", |v: Vec64<T>| {
        let std: Vec<T> = v.iter().take(1_000).cloned().collect();
        (v, Vec64::from(std))
    });
    bench(c, "index", |v: Vec64<T>| {
        let mut selected = 0usize;
        for i in 0..v.len() {
            selected += v[i].selected() as usize;
        }
        (v, selected)
    });
    bench(c, "index_mut", |mut v: Vec64<T>| {
        for i in 1..v.len() {
            v.swap(i - 1, i);
        }
        v
    });
    bench(c, "iter", |v: Vec64<T>| {
        let selected = v.iter().filter(|x| x.selected()).count();
        (v, selected)
    });
    bench(c, "into_iter", |v: Vec64<T>| v.into_iter().filter(T::selected).count());
    bench(c, "equality", |v: Vec64<T>| {
        let other = v.clone();
        let equal = v == other;
        (v, other, equal)
    });
    bench(c, "with_capacity", |v: Vec64<T>| {
        for _ in 0..64 {
            black_box(Vec64::<T>::with_capacity(16));
        }
        v
    });
    bench(c, "drop", |v: Vec64<T>| drop(v));
}

fn all(c: &mut Criterion) {
    basics::<u8>(c);
    basics::<u64>(c);
    basics::<String>(c);
    range_iterators::<u8>(c);
    range_iterators::<u64>(c);
    range_iterators::<String>(c);
    other_methods::<u8>(c);
    other_methods::<u64>(c);
    other_methods::<String>(c);
}

criterion_group!(benches, all);
criterion_main!(benches);
