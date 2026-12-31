//! Compares the C functions with `Vec`, using vectors that Rust also grows and frees.

#![cfg(feature = "c_api")]

use std::fmt::Debug;
use std::mem;
use std::ptr;

use vec64::Vec64;
use vec64::c_api::*;

/// Typed vector for calling the C functions in tests.
struct Caller<T>(Vec64<T>);

impl<T: Copy> Caller<T> {
    const SIZE: usize = size_of::<T>();

    fn new() -> Self {
        // SAFETY: the layout is the same for every element type, and nothing is allocated.
        Caller(unsafe { mem::transmute::<Vec64<u8>, Vec64<T>>(vec64_new()) })
    }

    fn vec(&mut self) -> *mut Vec64<u8> {
        (&raw mut self.0).cast()
    }
}

fn check_random_operations<T: Copy + PartialEq + Debug + Default>(item: impl Fn(usize) -> T) {
    let size = Caller::<T>::SIZE;
    let mut state = 7usize;
    let mut random = |limit: usize| {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) % limit.max(1)
    };
    let mut expected: Vec<T> = Vec::new();
    let mut c = Caller::<T>::new();
    let steps = if cfg!(miri) { 300 } else { 20_000 };
    for step in 0..steps {
        let len = expected.len();
        // Include an out of range position.
        let (a, b) = (random(len + 2), random(len + 2));
        let value = item(step);
        let source = (&raw const value).cast::<u8>();
        let mut out = T::default();
        let target = (&raw mut out).cast::<u8>();
        let v = c.vec();
        // SAFETY: `v` is valid, `size` matches `T`, and the other pointers refer to locals.
        unsafe {
            match random(15) {
                0 | 1 => {
                    assert!(vec64_push(v, source, size));
                    expected.push(value);
                }
                2 => {
                    assert_eq!(vec64_pop(v, target, size), len > 0);
                    assert_eq!(out, expected.pop().unwrap_or_default());
                }
                3 => {
                    assert_eq!(vec64_insert(v, a, source, size), a <= len);
                    if a <= len {
                        expected.insert(a, value);
                    }
                }
                4 => {
                    assert_eq!(vec64_remove(v, a, target, size), a < len);
                    assert_eq!(out, if a < len { expected.remove(a) } else { T::default() });
                }
                5 => {
                    assert_eq!(vec64_remove(v, a, ptr::null_mut(), size), a < len);
                    if a < len {
                        expected.remove(a);
                    }
                }
                6 | 7 => {
                    let items: Vec<T> = (0..random(20)).map(|i| item(step + i)).collect();
                    assert!(vec64_extend(v, items.as_ptr().cast(), items.len(), size));
                    expected.extend(items);
                }
                8 => {
                    assert_eq!(vec64_delete_range(v, a, b, size), a <= b && b <= len);
                    if a <= b && b <= len {
                        expected.drain(a..b);
                    }
                }
                9 => {
                    let new_len = random(len + 30);
                    assert!(vec64_resize(v, new_len, source, size));
                    expected.resize(new_len, value);
                }
                10 => {
                    vec64_truncate(v, a + len / 2);
                    expected.truncate(a + len / 2);
                }
                11 => {
                    vec64_shrink_to_fit(v, size);
                    assert_eq!(c.0.capacity(), len);
                }
                12 => {
                    let mut tail = Caller::<T>::new();
                    assert_eq!(vec64_split_off(v, a, tail.vec(), size), a <= len);
                    let removed = if a <= len { expected.split_off(a) } else { vec![] };
                    assert_eq!(tail.0, removed[..]);
                    assert!(vec64_append(v, tail.vec(), size));
                    assert!(tail.0.is_empty());
                    expected.extend(removed);
                }
                13 => {
                    let mut copy = Caller::<T>::new();
                    assert!(vec64_clone(copy.vec(), v, size));
                    assert_eq!(copy.0, expected[..]);
                    // Free the original through C and the copy in Rust.
                    vec64_free(v, size);
                    assert_eq!((c.0.len(), c.0.capacity()), (0, 0));
                    c = copy;
                }
                _ => {
                    // Grow memory from the C functions in Rust.
                    c.0.reserve(random(50));
                    c.0.push(value);
                    expected.push(value);
                }
            }
        }
        assert_eq!(c.0, expected[..], "step {step}");
        assert!(c.0.as_ptr() as usize % 64 == 0 && c.0.capacity() >= c.0.len());
    }
}

#[test]
fn random_operations_match_vec() {
    check_random_operations(|i| i as u8);
    check_random_operations(|i| i as f64);
    check_random_operations(|i| [i as u32, 1, 2]);
}

#[test]
fn large_vectors_grow_and_free_from_both_sides() {
    let count = if cfg!(miri) { 1_000 } else { 600_000 };
    let items: Vec<f64> = (0..count).map(|i| i as f64).collect();
    let mut c = Caller::<f64>::new();
    // SAFETY: `c` contains `f64` elements, and `items` is a separate allocation.
    unsafe {
        for part in items.chunks(count / 10) {
            assert!(vec64_extend(c.vec(), part.as_ptr().cast(), part.len(), 8));
        }
        assert_eq!(c.0, items[..]);
        c.0.reserve(count * 2);
        assert!(vec64_reserve(c.vec(), count * 5, 8));
        vec64_truncate(c.vec(), 10);
        vec64_shrink_to_fit(c.vec(), 8);
        assert_eq!((&c.0[..], c.0.capacity()), (&items[..10], 10));
        c.0.extend_from_slice(&items);
        vec64_free(c.vec(), 8);
        vec64_free(c.vec(), 8);
    }
    c.0.push(1.0);
    assert_eq!(c.0, [1.0]);
}

#[test]
fn growth_is_amortised() {
    let mut c = Caller::<u32>::new();
    let mut allocations = 0;
    for i in 0..10_000u32 {
        let capacity = c.0.capacity();
        // SAFETY: `c` contains `u32` elements, and `i` is a local variable.
        assert!(unsafe { vec64_push(c.vec(), (&raw const i).cast(), 4) });
        allocations += (c.0.capacity() != capacity) as usize;
    }
    assert!(allocations <= 13, "{allocations}");
}

#[test]
fn sizes_that_overflow_leave_the_vector_unchanged() {
    let mut c = Caller((0..3).collect::<Vec64<u64>>());
    let (pointer, capacity) = (c.0.as_ptr(), c.0.capacity());
    for (additional, size) in
        [(usize::MAX, 8), (usize::MAX / 8, 8), (isize::MAX as usize / 8, 8), (100, 0)]
    {
        // SAFETY: the call fails before it accesses any elements.
        assert!(!unsafe { vec64_reserve(c.vec(), additional, size) });
        assert_eq!((c.0.as_ptr(), c.0.capacity()), (pointer, capacity));
        assert_eq!(c.0, [0, 1, 2]);
    }
}

#[test]
fn empty_vectors_are_aligned_for_every_type() {
    let c = Caller::<u128>::new();
    assert_eq!((c.0.len(), c.0.capacity()), (0, 0));
    assert!(c.0.as_ptr().is_aligned() && c.0.as_slice().is_empty());
}

#[test]
fn vectors_can_add_their_own_elements() {
    fn check<T: Copy + PartialEq + Debug>(item: impl Fn(usize) -> T) {
        let size = size_of::<T>();
        for len in 1..12 {
            for index in 0..len {
                // Exact capacity, which reallocates while the source is in the old memory.
                let new = || Caller((0..len).map(&item).collect::<Vec64<T>>());
                let expected: Vec<T> = (0..len).map(&item).collect();
                // SAFETY: `source` refers to an element of the vector, and `size` matches `T`.
                unsafe {
                    let mut c = new();
                    let source = c.0.as_ptr().add(index).cast::<u8>();
                    assert!(vec64_push(c.vec(), source, size));
                    assert_eq!(c.0[..], [&expected[..], &[item(index)]].concat());

                    let mut c = new();
                    assert!(vec64_extend(c.vec(), c.0.as_ptr().cast(), len, size));
                    assert_eq!(c.0[..], [&expected[..], &expected[..]].concat());

                    let mut c = new();
                    let source = c.0.as_ptr().add(index).cast::<u8>();
                    assert!(vec64_resize(c.vec(), len + 3, source, size));
                    assert_eq!(c.0[..], [&expected[..], &[item(index); 3]].concat());

                    for position in 0..=len {
                        for spare in [0, 5] {
                            let mut c = new();
                            c.0.reserve(spare);
                            let source = c.0.as_ptr().add(index).cast::<u8>();
                            assert!(vec64_insert(c.vec(), position, source, size));
                            let mut inserted = expected.clone();
                            inserted.insert(position, item(index));
                            assert_eq!(c.0, inserted[..]);
                        }
                    }

                    let mut c = new();
                    assert!(!vec64_append(c.vec(), c.vec(), size));
                    assert_eq!(c.0, expected[..]);
                }
            }
        }
    }
    check(|i| i as u8);
    check(|i| i as f64);
    check(|i| [i as u32; 3]);
}
