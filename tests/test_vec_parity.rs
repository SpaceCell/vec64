//! Compares `Vec64` with the standard library's `Vec`.
//!
//! Each case runs the same code against both types and compares the results,
//! including lengths, capacities and the state left behind by a panic.

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt::Debug;
use std::hash::{BuildHasher, RandomState};
use std::mem;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::rc::Rc;

use ::vec64::{Drain, ExtractIf, IntoIter, Splice, Vec64, Vec64Alloc, vec64};

/// Evaluates the body with `$V` as `Vec` and then as `Vec64`, and asserts that
/// the results are equal.
macro_rules! same {
    ($V:ident => $body:expr) => {{
        let expected = {
            use std::vec::Vec as $V;
            $body
        };
        let actual = {
            use ::vec64::Vec64 as $V;
            $body
        };
        assert_eq!(expected, actual, "{}", stringify!($body));
    }};
}

/// Builds a vector with `$cap` slots from an iterator.
macro_rules! filled {
    ($V:ident, $cap:expr, $iter:expr) => {{
        let mut v = $V::with_capacity($cap);
        v.extend($iter);
        v
    }};
}

fn strings(n: usize) -> impl Iterator<Item = String> {
    (0..n).map(|i| i.to_string())
}

/// Records the order of drops, and can panic when dropped.
struct Tracked {
    id: usize,
    panics: bool,
    log: Rc<RefCell<Vec<usize>>>,
}

impl Tracked {
    /// Drops the element without a panic.
    fn discard(mut self) {
        self.panics = false;
    }
}

impl Drop for Tracked {
    fn drop(&mut self) {
        self.log.borrow_mut().push(self.id);
        if self.panics {
            panic!("drop {}", self.id);
        }
    }
}

fn tracked(
    n: usize,
    panic_on: Option<usize>,
    log: &Rc<RefCell<Vec<usize>>>,
) -> impl Iterator<Item = Tracked> {
    let log = log.clone();
    (0..n).map(move |id| Tracked { id, panics: panic_on == Some(id), log: log.clone() })
}

/// Reports `hint` as its size, regardless of the number of items.
struct Hinted<I> {
    inner: I,
    hint: (usize, Option<usize>),
}

impl<I: Iterator> Iterator for Hinted<I> {
    type Item = I::Item;
    fn next(&mut self) -> Option<I::Item> {
        self.inner.next()
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.hint
    }
}

fn panics<R>(f: impl FnOnce() -> R) -> bool {
    catch_unwind(AssertUnwindSafe(f)).is_err()
}

#[test]
fn every_stable_vec_method_matches_std() {
    // Construction and raw parts
    same!(V => { let v = V::<u32>::new(); (v.len(), v.capacity(), v.is_empty()) });
    same!(V => { let v = V::<u32>::with_capacity(10); (v.len(), v.capacity()) });
    same!(V => V::from_fn(5, |i| i * 2)[..].to_vec());
    same!(V => {
        let v = filled!(V, 7, strings(3));
        let address = v.as_ptr() as usize;
        let (ptr, len, cap) = v.into_raw_parts();
        let v = unsafe { V::from_raw_parts(ptr, len, cap) };
        (address == v.as_ptr() as usize, len, cap, v.to_vec())
    });
    same!(V => {
        let (ptr, len, cap) = filled!(V, 7, strings(3)).into_parts();
        let v = unsafe { V::from_parts(ptr, len, cap) };
        (len, cap, v.to_vec())
    });
    same!(V => {
        let (ptr, len, cap) = V::<u64>::new().into_raw_parts();
        unsafe { V::from_raw_parts(ptr, len, cap) }.to_vec()
    });

    // Views
    same!(V => {
        let mut v = filled!(V, 8, 0..5u64);
        v.as_mut_slice()[0] = 9;
        unsafe { *v.as_mut_ptr().add(1) = 8 };
        let _ = v.allocator();
        (v.as_slice().to_vec(), unsafe { *v.as_ptr().add(4) }, v.spare_capacity_mut().len())
    });
    same!(V => {
        let mut v = filled!(V, 8, 0..2u8);
        v.spare_capacity_mut()[0].write(7);
        unsafe { v.set_len(3) };
        v.to_vec()
    });

    // Capacity
    same!(V => { let mut v = filled!(V, 4, strings(4)); v.reserve(1); (v.capacity(), v.to_vec()) });
    same!(V => { let mut v = filled!(V, 4, strings(4)); v.reserve_exact(3); (v.capacity(), v.to_vec()) });
    same!(V => { let mut v = filled!(V, 4, strings(4)); (v.try_reserve(9), v.capacity()) });
    same!(V => { let mut v = filled!(V, 4, strings(4)); (v.try_reserve_exact(9), v.capacity()) });
    same!(V => {
        let mut v = filled!(V, 4, strings(4));
        (v.try_reserve(usize::MAX), v.try_reserve_exact(usize::MAX), v.capacity(), v.to_vec())
    });
    same!(V => { let mut v = filled!(V, 9, strings(4)); v.shrink_to(6); (v.capacity(), v.to_vec()) });
    same!(V => { let mut v = filled!(V, 9, strings(4)); v.shrink_to_fit(); (v.capacity(), v.to_vec()) });
    same!(V => { let mut v = filled!(V, 9, strings(0)); v.shrink_to_fit(); v.capacity() });
    same!(V => filled!(V, 9, strings(4)).into_boxed_slice().to_vec());
    same!(V => {
        let v = filled!(V, 4, strings(4));
        let slice = v.leak();
        slice[0].push('x');
        let copy = slice.to_vec();
        drop(unsafe { V::from_raw_parts(slice.as_mut_ptr(), 4, 4) });
        copy
    });

    // Single elements
    same!(V => {
        let mut v = V::new();
        let mut capacities = vec![];
        for s in strings(70) { v.push(s); capacities.push(v.capacity()); }
        (v.to_vec(), capacities)
    });
    same!(V => {
        let mut v = V::new();
        (0..200u8).map(|i| { v.push(i); v.capacity() }).collect::<Vec<_>>()
    });
    same!(V => { let mut v = V::new(); v.push_mut(1).add_assign_one(); v.to_vec() });
    same!(V => { let mut v = filled!(V, 3, strings(2)); (v.pop(), v.pop(), v.pop(), v.capacity()) });
    same!(V => {
        let mut v = filled!(V, 3, 0..3);
        (v.pop_if(|x| *x == 9), v.pop_if(|x| *x == 2), v.to_vec(), V::<i32>::new().pop_if(|_| true))
    });
    for index in [0, 2, 4] {
        same!(V => { let mut v = filled!(V, 4, strings(4)); v.insert(index, "new".into()); (v.capacity(), v.to_vec()) });
        same!(V => { let mut v = filled!(V, 9, 0..4); v.insert_mut(index, 7).add_assign_one(); v.to_vec() });
    }
    for index in [0, 2, 3] {
        same!(V => { let mut v = filled!(V, 4, strings(4)); (v.remove(index), v.to_vec(), v.capacity()) });
        same!(V => { let mut v = filled!(V, 4, strings(4)); (v.swap_remove(index), v.to_vec()) });
    }
    same!(V => {
        let mut v = filled!(V, 4, strings(4));
        (
            panics(|| v.insert(5, String::new())),
            panics(|| v.remove(4)),
            panics(|| v.swap_remove(4)),
            v.to_vec(),
        )
    });

    // Removal
    for len in [0, 2, 4, 9] {
        same!(V => { let mut v = filled!(V, 5, strings(4)); v.truncate(len); (v.capacity(), v.to_vec()) });
    }
    same!(V => { let mut v = filled!(V, 5, strings(4)); v.clear(); (v.capacity(), v.len()) });
    same!(V => { let mut v = filled!(V, 9, 0..9); v.retain(|x| x % 3 != 0); (v.capacity(), v.to_vec()) });
    same!(V => { let mut v = filled!(V, 9, 0..9); v.retain_mut(|x| { *x += 1; *x % 2 == 0 }); v.to_vec() });
    same!(V => { let mut v = filled!(V, 9, [1, 1, 2, 3, 3, 3, 1]); v.dedup(); v.to_vec() });
    same!(V => { let mut v = filled!(V, 9, [10, 11, 20, 21, 10]); v.dedup_by_key(|x| *x / 10); v.to_vec() });
    same!(V => { let mut v = filled!(V, 9, [5, 4, 6, 7, 1]); v.dedup_by(|a, b| a > b); v.to_vec() });
    same!(V => { let mut v = filled!(V, 9, strings(9)); (v.drain(2..5).collect::<Vec<_>>(), v.to_vec()) });
    same!(V => {
        let mut v = filled!(V, 9, strings(9));
        (v.splice(2..5, strings(7)).collect::<Vec<_>>(), v.capacity(), v.to_vec())
    });
    same!(V => {
        let mut v = filled!(V, 9, strings(9));
        (v.extract_if(1..7, |s| s.as_str() > "3").collect::<Vec<_>>(), v.capacity(), v.to_vec())
    });

    // Bulk changes
    same!(V => {
        let (mut a, mut b) = (filled!(V, 3, strings(3)), filled!(V, 5, strings(2)));
        a.append(&mut b);
        (a.capacity(), a.to_vec(), b.capacity(), b.len())
    });
    for at in [0, 2, 4] {
        same!(V => {
            let mut v = filled!(V, 6, strings(4));
            let tail = v.split_off(at);
            (v.capacity(), v.to_vec(), tail.capacity(), tail.to_vec())
        });
    }
    same!(V => { let mut v = filled!(V, 4, strings(4)); (panics(|| v.split_off(5)), v.to_vec()) });
    for len in [2, 4, 11] {
        same!(V => { let mut v = filled!(V, 4, strings(4)); v.resize(len, "x".into()); (v.capacity(), v.to_vec()) });
        same!(V => {
            let (mut v, mut n) = (filled!(V, 4, 0..4), 10);
            v.resize_with(len, || { n += 1; n });
            (v.capacity(), v.to_vec())
        });
    }
    same!(V => {
        let mut v = filled!(V, 4, strings(4));
        v.extend_from_slice(&["a".to_string(), "b".to_string()]);
        (v.capacity(), v.to_vec())
    });
    same!(V => { let mut v = filled!(V, 4, 0..4u8); v.extend_from_slice(&[7; 100]); (v.capacity(), v.to_vec()) });
    same!(V => { let mut v = filled!(V, 4, strings(4)); v.extend_from_within(1..=2); (v.capacity(), v.to_vec()) });
    same!(V => { let mut v = filled!(V, 4, strings(4)); (panics(|| v.extend_from_within(2..5)), v.to_vec()) });
    same!(V => {
        let v = filled!(V, 4, [[1, 2], [3, 4], [5, 6]]).into_flattened();
        (v.capacity(), v.to_vec())
    });
    same!(V => filled!(V, 4, [[0u8; 0]; 3]).into_flattened().len());

    // Traits
    same!(V => { let v = filled!(V, 9, strings(4)); let c = v.clone(); (c == v, c.capacity(), format!("{c:?}")) });
    same!(V => { let mut v = V::new(); v.extend(strings(5)); (v.capacity(), v.to_vec()) });
    same!(V => strings(5).collect::<V<_>>().to_vec());
    same!(V => {
        let mut iter = filled!(V, 9, strings(6)).into_iter();
        (iter.next(), iter.next_back(), iter.nth(1), iter.as_slice().to_vec())
    });
    same!(V => { let v = filled!(V, 9, 0..4); (&v).into_iter().sum::<i32>() });
    same!(V => { let mut v = filled!(V, 9, 0..4); (&mut v).into_iter().for_each(|x| *x += 1); v.to_vec() });
}

trait AddAssignOne {
    fn add_assign_one(&mut self);
}

impl AddAssignOne for i32 {
    fn add_assign_one(&mut self) {
        *self += 1;
    }
}

#[test]
fn zero_sized_elements_match_std() {
    same!(V => {
        let mut v = V::new();
        let empty = (v.capacity(), v.len());
        for _ in 0..5 { v.push(()); }
        v.insert(2, ());
        v.reserve(100);
        v.shrink_to_fit();
        (empty, v.len(), v.capacity(), v.pop(), v.spare_capacity_mut().len())
    });
    same!(V => {
        let mut v = filled!(V, 0, [(); 9]);
        let drained = { let mut d = v.drain(2..7); (d.next(), d.next_back(), d.len()) };
        (drained, v.len())
    });
    same!(V => { let mut v = filled!(V, 0, [(); 9]); (v.splice(2..4, [(); 6]).count(), v.len()) });
    same!(V => {
        let (mut v, mut n) = (filled!(V, 0, [(); 9]), 0);
        (v.extract_if(1..8, |_| { n += 1; n % 2 == 0 }).count(), v.len())
    });
    same!(V => { let mut v = filled!(V, 0, [(); 9]); mem::forget(v.drain(3..5)); v.len() });

    thread_local!(static DROPS: RefCell<usize> = const { RefCell::new(0) });
    struct Counted;
    impl Drop for Counted {
        fn drop(&mut self) {
            DROPS.with(|d| *d.borrow_mut() += 1);
        }
    }
    same!(V => {
        DROPS.with(|d| *d.borrow_mut() = 0);
        let mut v = filled!(V, 0, (0..9).map(|_| Counted));
        drop(v.drain(1..4).next());
        let after_drain = DROPS.with(|d| *d.borrow());
        let len = v.len();
        drop(v);
        (after_drain, len, DROPS.with(|d| *d.borrow()))
    });
}

/// Ranges at the start, middle and end of a vector, including empty and full ones.
fn ranges(n: usize) -> Vec<std::ops::Range<usize>> {
    vec![0..0, n / 2..n / 2, n..n, 0..n, 0..3, 3..6, n - 3..n]
}

#[test]
fn drain_matches_std_for_every_range() {
    for range in ranges(10) {
        for (front, back) in [(0, 0), (1, 0), (0, 1), (2, 1), (9, 9)] {
            same!(V => {
                let mut v = filled!(V, 13, strings(10));
                let mut d = v.drain(range.clone());
                let start = (d.len(), d.size_hint());
                let a: Vec<_> = d.by_ref().take(front).collect();
                let b: Vec<_> = d.by_ref().rev().take(back).collect();
                let debug = format!("{d:?}").replace("Drain(", "IntoIter(");
                let rest = (d.as_slice().to_vec(), d.as_ref().len(), debug);
                drop(d);
                (start, a, b, rest, v.to_vec(), v.capacity())
            });
        }
        same!(V => {
            let mut v = filled!(V, 13, strings(10));
            let mut out = V::new();
            out.extend(v.drain(range.clone()));
            (out.to_vec(), v.drain(..).collect::<V<_>>().to_vec(), v.len())
        });
    }
}

#[test]
fn range_forms_and_invalid_ranges_match_std() {
    use std::ops::Bound::{Excluded, Included, Unbounded};
    same!(V => { let mut v = filled!(V, 9, 0..9); (v.drain(..=2).collect::<Vec<_>>(), v.to_vec()) });
    same!(V => { let mut v = filled!(V, 9, 0..9); (v.drain(4..).collect::<Vec<_>>(), v.to_vec()) });
    same!(V => {
        let mut v = filled!(V, 9, 0..9);
        (v.drain((Excluded(1), Included(4))).collect::<Vec<_>>(), v.to_vec())
    });
    #[allow(clippy::reversed_empty_ranges)]
    for bounds in [
        (Included(5), Excluded(4)),
        (Included(0), Excluded(10)),
        (Included(10), Unbounded),
        (Excluded(usize::MAX), Unbounded),
        (Unbounded, Included(usize::MAX)),
    ] {
        same!(V => {
            let mut v = filled!(V, 9, 0..9);
            (
                panics(|| drop(v.drain(bounds))),
                panics(|| drop(v.splice(bounds, [1]))),
                panics(|| drop(v.extract_if(bounds, |_| true))),
                v.to_vec(),
            )
        });
    }
}

#[test]
fn splice_matches_std() {
    for range in ranges(10) {
        for count in [0, 1, 3, 4, 20] {
            let hints = [
                (count, Some(count)),
                (0, None),
                (0, Some(0)),
                (count / 2, None),
                (count + 5, Some(count + 5)),
            ];
            for hint in hints {
                same!(V => {
                    let mut v = filled!(V, 11, strings(10));
                    let new = Hinted { inner: (0..count).map(|i| format!("n{i}")), hint };
                    let removed: Vec<_> = v.splice(range.clone(), new).collect();
                    (removed, v.to_vec(), v.capacity())
                });
            }
            same!(V => {
                let mut v = filled!(V, 11, strings(10));
                let mut s = v.splice(range.clone(), (0..count).map(|i| format!("n{i}")));
                let ends = (s.next(), s.next_back(), s.len());
                drop(s);
                (ends, v.to_vec())
            });
        }
    }
    // Zero capacity to spare, which reallocates while the tail is in use.
    same!(V => {
        let mut v = filled!(V, 4, strings(4));
        v.splice(1..2, strings(50));
        (v.to_vec(), v.capacity())
    });
    same!(V => {
        let mut v = filled!(V, 9, 0..3);
        format!("{:?}", v.splice(1..2, [7, 8].into_iter().map(|x| x + 1).collect::<Vec<i32>>()))
    });
}

#[test]
fn extract_if_matches_std() {
    for range in ranges(10) {
        for taken in [0, 1, 2, 99] {
            same!(V => {
                let mut v = filled!(V, 11, strings(10));
                let mut it = v.extract_if(range.clone(), |s| s.parse::<u32>().unwrap() % 2 == 0);
                let hint = it.size_hint();
                let removed: Vec<_> = it.by_ref().take(taken).collect();
                let state = format!("{it:?}");
                drop(it);
                (hint, removed, state, v.to_vec(), v.capacity())
            });
        }
    }
}

/// The elements that leak here are reported by Miri unless leak checks are off.
#[test]
fn leaked_iterators_match_std() {
    for range in ranges(10) {
        same!(V => {
            let mut v = filled!(V, 13, strings(10));
            mem::forget(v.drain(range.clone()));
            let left = v.to_vec();
            v.push("after".to_string());
            (left, v.to_vec(), v.capacity())
        });
        same!(V => {
            let mut v = filled!(V, 11, strings(10));
            mem::forget(v.splice(range.clone(), ["x".to_string()]));
            v.to_vec()
        });
        same!(V => {
            let mut v = filled!(V, 11, strings(10));
            let mut it = v.extract_if(range.clone(), |_| true);
            let first = it.next();
            mem::forget(it);
            (first, v.to_vec())
        });
    }
}

#[test]
fn wrong_size_hints_match_std() {
    let hints = [
        (0, None),
        (0, Some(0)),
        (1, Some(1)),
        (3, Some(3)),
        (50, Some(50)),
        // Bounds that differ, which is the case for iterators such as `filter`.
        (2, None),
        (0, Some(50)),
        (2, Some(5)),
        (30, Some(40)),
    ];
    for hint in hints {
        same!(V => Hinted { inner: strings(10), hint }.collect::<V<_>>().to_vec());
        same!(V => {
            let mut v = filled!(V, 4, strings(2));
            v.extend(Hinted { inner: strings(10), hint });
            (v.to_vec(), v.capacity())
        });
    }
}

/// Runs `$op` on tracked elements. Returns the remaining elements and the order of
/// drops, along with whether it panicked.
macro_rules! tracked_state {
    ($V:ident, $panic_on:expr, |$v:ident, $log:ident| $op:expr) => {{
        let $log = Rc::new(RefCell::new(vec![]));
        let mut $v = filled!($V, 16, tracked(10, $panic_on, &$log));
        let panicked = panics(|| $op);
        let left: Vec<_> = $v.iter().map(|t| t.id).collect();
        let during = $log.take();
        let panicked_after = panics(|| drop($v));
        (panicked, left, during, panicked_after, $log.take())
    }};
}

#[test]
fn panicking_drops_match_std() {
    for panic_on in [None, Some(2), Some(3), Some(5), Some(9)] {
        for range in ranges(10) {
            same!(V => tracked_state!(V, panic_on, |v, _log| drop(v.drain(range.clone()))));
            same!(V => tracked_state!(V, panic_on, |v, _log| {
                let mut d = v.drain(range.clone());
                d.next().into_iter().for_each(Tracked::discard);
                d.next_back().into_iter().for_each(Tracked::discard);
            }));
            same!(V => tracked_state!(V, panic_on, |v, log| {
                drop(v.splice(range.clone(), tracked(4, None, &log).map(|mut t| { t.id += 100; t })))
            }));
            same!(V => tracked_state!(V, panic_on, |v, _log| {
                v.extract_if(range.clone(), |t| t.id % 3 != 1).for_each(drop)
            }));
        }
        same!(V => tracked_state!(V, panic_on, |v, _log| v.truncate(4)));
        same!(V => tracked_state!(V, panic_on, |v, _log| v.clear()));
        same!(V => tracked_state!(V, panic_on, |v, _log| v.retain(|t| t.id % 3 == 0)));
        same!(V => tracked_state!(V, panic_on, |v, _log| v.dedup_by_key(|t| t.id / 3)));
        same!(V => tracked_state!(V, panic_on, |v, _log| {
            let mut iter = mem::take(&mut v).into_iter();
            iter.next().into_iter().for_each(Tracked::discard);
            drop(iter)
        }));
    }
}

#[test]
fn delete_range_matches_a_dropped_drain() {
    for panic_on in [None, Some(3), Some(5)] {
        for range in ranges(10) {
            let expected = tracked_state!(Vec, panic_on, |v, _log| drop(v.drain(range.clone())));
            let actual =
                tracked_state!(Vec64, panic_on, |v, _log| v.delete_range(range.start, range.end));
            assert_eq!(expected, actual, "{range:?} {panic_on:?}");
        }
    }
}

#[test]
fn panicking_closures_and_replacements_match_std() {
    for range in ranges(10) {
        for stop in [0, 1, 4, 5] {
            same!(V => tracked_state!(V, None, |v, _log| {
                let mut calls = 0;
                v.extract_if(range.clone(), |t| {
                    calls += 1;
                    assert!(calls <= stop, "filter");
                    t.id % 2 == 0
                }).for_each(drop)
            }));
            for hint in [(0, None), (2, None), (9, Some(9))] {
                same!(V => tracked_state!(V, None, |v, log| {
                    let inner = tracked(8, None, &log).map(|mut t| {
                        t.id += 100;
                        assert!(t.id < 100 + stop, "replacement");
                        t
                    });
                    drop(v.splice(range.clone(), Hinted { inner, hint }))
                }));
            }
        }
    }
    for stop in [0, 1, 4, 5] {
        same!(V => tracked_state!(V, None, |v, _log| {
            v.retain(|t| { assert!(t.id < stop, "retain"); t.id % 2 == 0 })
        }));
        same!(V => tracked_state!(V, None, |v, _log| {
            v.dedup_by(|a, b| { assert!(a.id <= stop, "dedup"); a.id / 2 == b.id / 2 })
        }));
        same!(V => tracked_state!(V, None, |v, log| {
            v.extend(tracked(30, None, &log).inspect(|t| assert!(t.id < stop * 5, "extend")))
        }));
        same!(V => tracked_state!(V, None, |v, log| {
            let source = tracked(60, None, &log);
            v.extend(source.filter(|t| { assert!(t.id < stop * 10, "extend"); t.id % 2 == 0 }))
        }));
        same!(V => tracked_state!(V, None, |v, log| {
            let source = tracked(60, None, &log);
            let kept = source.filter(|t| { assert!(t.id < stop * 10, "collect"); t.id % 2 == 0 });
            v.append(&mut kept.collect::<V<_>>())
        }));
        same!(V => tracked_state!(V, None, |v, log| {
            let mut n = 0;
            v.resize_with(40, || {
                n += 1;
                assert!(n < stop * 5, "resize");
                Tracked { id: 100 + n, panics: false, log: log.clone() }
            })
        }));
    }
}

#[test]
fn panicking_clones_match_std() {
    thread_local!(static LIVE: RefCell<isize> = const { RefCell::new(0) });
    #[derive(Debug, PartialEq)]
    struct Fragile(usize);
    impl Fragile {
        fn new(id: usize) -> Self {
            LIVE.with(|l| *l.borrow_mut() += 1);
            Fragile(id)
        }
    }
    impl Clone for Fragile {
        fn clone(&self) -> Self {
            assert!(self.0 != 3, "clone");
            Fragile::new(self.0)
        }
    }
    impl Drop for Fragile {
        fn drop(&mut self) {
            LIVE.with(|l| *l.borrow_mut() -= 1);
        }
    }
    same!(V => {
        let mut v = filled!(V, 5, (0..5).map(Fragile::new));
        let cloned = panics(|| v.clone());
        let source: Vec<_> = (0..5).map(Fragile::new).collect();
        let extended = panics(|| v.extend_from_slice(&source));
        let ids: Vec<_> = v.iter().map(|f| f.0).collect();
        (cloned, extended, ids, LIVE.with(|l| *l.borrow()))
    });
    LIVE.with(|l| assert_eq!(*l.borrow(), 0));
}

#[test]
fn iterators_feed_extend_and_collect() {
    fn check<T: Clone + Debug + PartialEq>(source: Vec<T>) {
        let half = source.len() / 2;
        let mut v: Vec64<T> = source.iter().cloned().collect();
        let mut out: Vec64<T> = Vec64::new();
        out.extend(v.drain(..half));
        assert_eq!(out[..], source[..half]);
        assert_eq!(v[..], source[half..]);
        out.extend(v);
        assert_eq!(out[..], source[..]);
        let odd: Vec64<T> = {
            let mut i = 0;
            out.extract_if(.., |_| { i += 1; i % 2 == 0 }).collect()
        };
        assert_eq!(odd.len() + out.len(), source.len());
        let removed: Vec64<T> = out.splice(.., odd).collect();
        assert_eq!(removed.len() + out.len(), source.len());
        assert_eq!(out.as_ptr() as usize % 64, 0);
    }
    let n = if cfg!(miri) { 100 } else { 100_000 };
    check((0..n).map(|i| i as u8).collect());
    check((0..n).map(|i| i as u64).collect());
    check((0..n).map(|i| i.to_string()).collect());
}

/// Compares moving a drain into `$out` with `Vec`, for every range, after
/// consuming elements from each end. The result includes both vectors.
macro_rules! drain_into {
    ($n:expr, $source:expr, |$drain:ident, $V:ident| $out:expr) => {
        for range in ranges($n) {
            for (front, back) in [(0, 0), (1, 0), (0, 2), (2, 1), ($n, $n)] {
                same!($V => {
                    let mut v = filled!($V, $n + 3, $source);
                    let mut $drain = v.drain(range.clone());
                    let used = (
                        $drain.by_ref().take(front).collect::<Vec<_>>(),
                        $drain.by_ref().rev().take(back).collect::<Vec<_>>(),
                    );
                    let out = $out;
                    let state = (v.to_vec(), v.capacity());
                    // The source remains usable once the tail is in place.
                    v.extend($source.take(2));
                    (used, out.to_vec(), out.capacity(), state, v.to_vec())
                });
            }
        }
    };
}

#[test]
fn extend_from_drain_matches_std() {
    // An empty target, one with space to spare, one that is exactly full, and
    // one that has to grow.
    for (len, capacity) in [(0, 0), (2, 30), (5, 5), (3, 6)] {
        drain_into!(10, strings(10), |drain, V| {
            let mut out = filled!(V, capacity, strings(len));
            out.extend(drain);
            out
        });
        drain_into!(10, (0..10).map(|i| i as u8), |drain, V| {
            let mut out = filled!(V, capacity, 0..len as u8);
            out.extend(drain);
            out
        });
        drain_into!(10, (0..10).map(|i| Aligned(i.to_string())), |drain, V| {
            let mut out = filled!(V, capacity, strings(len).map(Aligned));
            out.extend(drain);
            out
        });
        drain_into!(10, (0..10).map(|_| ()), |drain, V| {
            let mut out = filled!(V, capacity, (0..len).map(|_| ()));
            out.extend(drain);
            out
        });
    }
}

#[test]
fn collect_from_drain_matches_std() {
    drain_into!(10, strings(10), |drain, V| drain.collect::<V<_>>());
    drain_into!(10, (0..10).map(|i| i as u8), |drain, V| drain.collect::<V<_>>());
    drain_into!(10, (0..10).map(|i| Aligned(i.to_string())), |drain, V| drain.collect::<V<_>>());
    drain_into!(10, (0..10).map(|_| ()), |drain, V| drain.collect::<V<_>>());
}

#[test]
fn adapted_drains_match_std() {
    drain_into!(10, strings(10), |drain, V| drain.map(|s| s + "!").collect::<V<_>>());
    drain_into!(10, strings(10), |drain, V| drain.rev().collect::<V<_>>());
    drain_into!(10, strings(10), |drain, V| {
        let (mut drain, mut out) = (drain, V::with_capacity(20));
        out.extend(drain.by_ref());
        assert_eq!(drain.len(), 0);
        out
    });
}

#[test]
fn moving_a_drain_drops_each_element_once() {
    for panic_on in [None, Some(0), Some(4), Some(9)] {
        for range in ranges(10) {
            same!(V => tracked_state!(V, panic_on, |v, log| {
                let mut out = filled!(V, 1, tracked(1, None, &log));
                let mut drain = v.drain(range.clone());
                drain.next().into_iter().for_each(Tracked::discard);
                drain.next_back().into_iter().for_each(Tracked::discard);
                out.extend(drain);
                // Nothing in the block is dropped until `out` is.
                log.borrow_mut().push(1000 + out.len());
            }));
            same!(V => tracked_state!(V, panic_on, |v, log| {
                let out: V<_> = v.drain(range.clone()).collect();
                log.borrow_mut().push(1000 + out.len());
            }));
        }
    }
}

#[test]
fn a_panic_while_reserving_for_a_drain_matches_std() {
    thread_local!(static DROPS: RefCell<usize> = const { RefCell::new(0) });
    struct Counted;
    impl Drop for Counted {
        fn drop(&mut self) {
            DROPS.with(|d| *d.borrow_mut() += 1);
        }
    }
    same!(V => {
        DROPS.with(|d| *d.borrow_mut() = 0);
        let mut v = filled!(V, 0, (0..9).map(|_| Counted));
        // Zero-sized elements allow the length to approach its limit.
        let mut full = mem::ManuallyDrop::new(V::<Counted>::new());
        unsafe { full.set_len(usize::MAX - 1) };
        let panicked = panics(|| full.extend(v.drain(2..6)));
        (panicked, v.len(), full.len(), DROPS.with(|d| *d.borrow()))
    });
}

#[test]
fn drains_with_borrowed_elements_can_move() {
    let text: Vec<String> = strings(6).collect();
    same!(V => {
        let mut v = filled!(V, 6, text.iter().map(String::as_str));
        let mut out: V<&str> = V::new();
        out.extend(v.drain(1..3));
        let collected: V<&str> = v.drain(2..).collect();
        (out.to_vec(), collected.to_vec(), v.to_vec())
    });
    // A vector of `&'static str` drains into one with a shorter lifetime.
    let mut fixed: Vec64<&'static str> = vec64!["a", "b"];
    let mut out: Vec64<&str> = vec64![text[0].as_str()];
    out.extend(fixed.drain(..));
    assert_eq!(out[..], ["0", "a", "b"]);
}

#[test]
fn large_drains_move_between_allocations() {
    let n = if cfg!(miri) { 300 } else { 300_000 };
    let mut v: Vec64<u64> = (0..n).collect();
    let mut out: Vec64<u64> = vec64![7; 3];
    out.extend(v.drain(10..n as usize - 10));
    assert_eq!(out.len(), n as usize - 17);
    assert!(out[3..].iter().copied().eq(10..n - 10));
    assert!(v.iter().copied().eq((0..10).chain(n - 10..n)));
    assert_eq!(out.as_ptr() as usize % 64, 0);
    let rest: Vec64<u64> = v.drain(..).collect();
    assert_eq!((rest.len(), v.len()), (20, 0));
}

/// An element that `Vec` already aligns to 64 bytes.
#[repr(align(64))]
#[derive(Clone, Debug, PartialEq)]
struct Aligned(String);

#[repr(align(128))]
struct Aligned128(#[allow(dead_code)] u8);

#[test]
fn from_vec_reuses_memory_for_aligned_elements() {
    let source: Vec<_> = strings(5).map(Aligned).collect();
    let copy = source.clone();
    let (address, capacity) = (source.as_ptr() as usize, source.capacity());
    let mut v = Vec64::from(source);
    assert_eq!(v.as_ptr() as usize, address);
    assert_eq!(v.capacity(), capacity);
    assert_eq!(v[..], copy[..]);

    // The memory grows, shrinks and is freed as any other.
    v.extend(strings(100).map(Aligned));
    v.truncate(3);
    v.shrink_to_fit();
    assert_eq!(v[..], copy[..3]);

    let source: Vec<_> = (0..3).map(Aligned128).collect();
    let address = source.as_ptr() as usize;
    assert_eq!(Vec64::from(source).as_ptr() as usize, address);

    let empty = Vec64::from(Vec::<Aligned>::new());
    assert_eq!((empty.len(), empty.capacity()), (0, 0));
}

#[test]
fn from_vec_copies_elements_with_a_smaller_alignment() {
    let mut source = Vec::with_capacity(50);
    source.extend(0..5u64);
    let address = source.as_ptr() as usize;
    let v = Vec64::from(source);
    assert_ne!(v.as_ptr() as usize, address);
    assert_eq!(v.as_ptr() as usize % 64, 0);
    assert_eq!((&v[..], v.capacity()), (&[0, 1, 2, 3, 4][..], 5));
}

#[cfg(all(feature = "mmap", target_os = "linux", not(miri)))]
#[test]
fn from_vec_copies_sizes_that_use_a_memory_mapping() {
    // The capacity decides, as it determines how the memory is freed.
    let mut source = Vec::with_capacity(1 << 20);
    source.extend(strings(5).map(Aligned));
    let copy = source.clone();
    let address = source.as_ptr() as usize;
    let v = Vec64::from(source);
    assert_ne!(v.as_ptr() as usize, address);
    assert_eq!(v[..], copy[..]);

    let source: Vec<_> = strings(1 << 14).map(Aligned).collect();
    let v = Vec64::from(source);
    assert_eq!(v.len(), 1 << 14);
    assert_eq!(v[9].0, "9");
}

#[test]
fn std_vec_with_the_same_allocator_converts_without_copying() {
    let v = vec64!["a".to_string(), "b".to_string()];
    let address = v.as_ptr() as usize;
    let std_vec: Vec<String, Vec64Alloc> = v.into();
    assert_eq!(std_vec.as_ptr() as usize, address);
    let v = Vec64::from(std_vec);
    assert_eq!(v.as_ptr() as usize, address);
    assert_eq!(v[..], ["a", "b"]);
}

#[test]
fn auto_traits_and_variance_match_std() {
    fn send<T: Send>() {}
    fn sync<T: Sync>() {}
    send::<Vec64<String>>();
    sync::<Vec64<String>>();
    send::<IntoIter<String>>();
    send::<Drain<'_, String>>();
    sync::<Drain<'_, String>>();
    send::<Splice<'_, std::vec::IntoIter<String>>>();
    send::<ExtractIf<'_, String, fn(&mut String) -> bool>>();

    fn shorten<'a>(v: Vec64<&'static str>, _: &'a str) -> Vec64<&'a str> {
        v
    }
    fn shorten_drain<'v, 'a>(d: Drain<'v, &'static str>, _: &'a str) -> Drain<'v, &'a str> {
        d
    }
    let local = String::from("local");
    let mut fixed = vec64!["a", "b"];
    assert!(shorten_drain(fixed.drain(..1), &local).eq(["a"]));
    let mut v = shorten(vec64!["static"], &local);
    v.push(&local);
    assert_eq!(v[..], ["static", "local"]);
}

#[test]
fn every_way_to_consume_a_drain_matches_std() {
    for range in ranges(10) {
        same!(V => tracked_state!(V, None, |v, _log| drop(v.drain(range.clone()).nth(1))));
        same!(V => tracked_state!(V, None, |v, _log| drop(v.drain(range.clone()).nth_back(1))));
        same!(V => tracked_state!(V, None, |v, _log| drop(v.drain(range.clone()).nth(99))));
        same!(V => tracked_state!(V, None, |v, log| {
            let count = v.drain(range.clone()).count();
            log.borrow_mut().push(1000 + count);
        }));
        same!(V => tracked_state!(V, None, |v, _log| drop(v.drain(range.clone()).last())));
        same!(V => tracked_state!(V, None, |v, _log| drop(v.drain(range.clone()).find(|t| t.id == 4))));
        same!(V => tracked_state!(V, None, |v, log| {
            let all = v.drain(range.clone()).all(|t| t.id < 4);
            log.borrow_mut().push(1000 + all as usize);
        }));
        same!(V => tracked_state!(V, None, |v, _log| drop(v.drain(range.clone()).rfind(|t| t.id == 4))));
        same!(V => tracked_state!(V, None, |v, log| {
            let sum = v.drain(range.clone()).fold(0, |sum, t| sum + t.id);
            log.borrow_mut().push(1000 + sum);
        }));
        // A panic while the iterator runs its own loop.
        for stop in [0, 4] {
            same!(V => tracked_state!(V, None, |v, _log| {
                v.drain(range.clone()).for_each(|t| assert!(t.id < stop, "stop"))
            }));
            same!(V => tracked_state!(V, None, |v, _log| {
                v.drain(range.clone()).rev().for_each(|t| assert!(t.id > stop, "stop"))
            }));
            same!(V => tracked_state!(V, None, |v, _log| {
                let out: V<_> = v.drain(range.clone()).inspect(|t| assert!(t.id < stop, "stop")).collect();
                drop(out)
            }));
        }
        for panic_on in [Some(3), Some(5)] {
            same!(V => tracked_state!(V, panic_on, |v, _log| drop(v.drain(range.clone()).nth(2))));
            same!(V => tracked_state!(V, panic_on, |v, _log| {
                let _ = v.drain(range.clone()).count();
            }));
        }
    }
}

/// std reuses the memory of a `vec::IntoIter` in some conversions. That would
/// give the memory of a `Vec64` a second owner if it applied to a drain.
#[test]
fn std_collections_do_not_reuse_the_memory_of_a_drain() {
    use std::collections::{BinaryHeap, LinkedList, VecDeque};

    fn outside<T>(source: &Vec64<T>, first: *const T) {
        let start = source.as_ptr() as usize;
        let end = start + source.capacity() * size_of::<T>();
        assert!(!(start..end).contains(&(first as usize)), "memory was reused");
    }

    for range in ranges(10) {
        for used in [0, 1, 2] {
            let expected: Vec<String> = strings(10).collect::<Vec<_>>()[range.clone()]
                .iter()
                .skip(used)
                .cloned()
                .collect();
            let source = || filled!(Vec64, 12, strings(10));
            macro_rules! check {
                (|$drain:ident| $collect:expr, |$out:ident| $first:expr) => {{
                    let mut v = source();
                    let $out = {
                        let mut $drain = v.drain(range.clone());
                        (0..used).for_each(|_| drop($drain.next()));
                        $collect
                    };
                    if !expected.is_empty() {
                        outside(&v, $first);
                    }
                    assert_eq!(v.len(), 10 - range.len());
                    // Both owners can write to and free their memory.
                    v.extend(strings(20));
                    drop(v);
                    $out.into_iter().collect::<Vec<_>>()
                }};
            }
            assert_eq!(check!(|d| d.collect::<Vec<_>>(), |o| o.as_ptr()), expected);
            assert_eq!(check!(|d| Vec::from_iter(d), |o| o.as_ptr()), expected);
            assert_eq!(check!(|d| d.map(|s| s).collect::<Vec<_>>(), |o| o.as_ptr()), expected);
            assert_eq!(
                check!(|d| d.enumerate().map(|(_, s)| s).filter(|_| true).collect::<Vec<_>>(), |o| o
                    .as_ptr()),
                expected
            );
            assert_eq!(check!(|d| d.collect::<VecDeque<_>>(), |o| &o[0]), expected);
            assert_eq!(check!(|d| d.collect::<Vec64<_>>(), |o| o.as_ptr()), expected);
            assert_eq!(
                check!(|d| d.collect::<Box<[_]>>().into_vec(), |o| o.as_ptr()),
                expected
            );
            assert_eq!(
                check!(|d| d.collect::<Rc<[_]>>().to_vec(), |o| o.as_ptr()),
                expected
            );
            assert_eq!(
                check!(|d| d.collect::<LinkedList<_>>(), |o| o.front().unwrap()),
                expected
            );
            let mut sorted = expected.clone();
            sorted.sort();
            assert_eq!(
                check!(|d| d.collect::<BinaryHeap<_>>().into_sorted_vec(), |o| o.as_ptr()),
                sorted
            );
            assert_eq!(
                check!(
                    |d| {
                        let mut out = VecDeque::new();
                        out.extend(d);
                        out
                    },
                    |o| &o[0]
                ),
                expected
            );
        }
    }
}

/// `Drain` relies on std dropping the remaining elements of a `vec::IntoIter`,
/// then releasing its memory, and then dropping its allocator.
#[test]
fn std_into_iter_drops_its_allocator_last_and_once() {
    use std::alloc::{AllocError, Allocator, Global, Layout};
    use std::ptr::NonNull;

    const RELEASED: usize = 1_000;
    const ALLOCATOR: usize = 2_000;

    struct Logged(Rc<RefCell<Vec<usize>>>);
    // SAFETY: every call is forwarded to the global allocator.
    unsafe impl Allocator for Logged {
        fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
            Global.allocate(layout)
        }
        unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
            self.0.borrow_mut().push(RELEASED);
            // SAFETY: `ptr` was allocated by `allocate` above.
            unsafe { Global.deallocate(ptr, layout) }
        }
    }
    impl Drop for Logged {
        fn drop(&mut self) {
            self.0.borrow_mut().push(ALLOCATOR);
        }
    }

    type Iter = <Vec<Tracked, Logged> as IntoIterator>::IntoIter;
    let run = |n: usize, panic_on: Option<usize>, consume: &dyn Fn(Iter)| {
        let log = Rc::new(RefCell::new(vec![]));
        let mut v = Vec::with_capacity_in(n, Logged(log.clone()));
        v.extend(tracked(n, panic_on, &log));
        let iter = v.into_iter();
        log.borrow_mut().clear();
        let panicked = panics(|| consume(iter));
        (panicked, log.take())
    };
    let all = |panicked| (panicked, vec![0, 1, 2, 3, RELEASED, ALLOCATOR]);
    assert_eq!(run(4, None, &|iter| drop(iter)), all(false));
    assert_eq!(run(4, Some(1), &|iter| drop(iter)), all(true));
    assert_eq!(run(4, None, &|iter| iter.for_each(drop)), all(false));
    assert_eq!(run(4, Some(1), &|iter| iter.for_each(drop)), all(true));
    assert_eq!(run(4, None, &|iter| Vec::new().extend(iter)), {
        // Elements move out of the iterator, which then has none to drop.
        (false, vec![RELEASED, ALLOCATOR, 0, 1, 2, 3])
    });
    // No memory is released without an allocation. The allocator still drops.
    assert_eq!(run(0, None, &|iter| drop(iter)), (false, vec![ALLOCATOR]));
    assert_eq!(run(0, None, &|iter| assert_eq!(iter.count(), 0)), (false, vec![ALLOCATOR]));

    let log = Rc::new(RefCell::new(vec![]));
    let mut v = Vec::new_in(Logged(log.clone()));
    v.extend([(); 3]);
    let mut iter = v.into_iter();
    iter.next();
    drop(iter);
    assert_eq!(log.take(), [ALLOCATOR]);
}

#[test]
fn capacities_match_std_while_growing() {
    same!(V => {
        let mut v = V::new();
        let mut capacities = vec![];
        for i in 0..200usize {
            match i % 7 {
                0 => v.extend_from_slice(&[i, i + 1, i + 2]),
                1 => v.extend((0..i).filter(|x| x % 5 == 0)),
                2 => v.extend([i; 2]),
                3 => v.insert(v.len() / 2, i),
                4 => v.resize(v.len() + 5, i),
                5 => v.extend_from_within(..3),
                _ => v.extend(Some(i)),
            }
            capacities.push((v.len(), v.capacity()));
        }
        (v.to_vec(), capacities)
    });
    // `Vec64` reserves the upper bound when collecting, and `Vec` the lower bound.
    same!(V => (0..1000).filter(|x| x % 3 == 0).collect::<V<_>>().to_vec());
    same!(V => {
        let nested = [vec![1, 2], vec![], vec![3; 40]];
        nested.into_iter().flatten().collect::<V<_>>().to_vec()
    });
    same!(V => {
        let mut v = filled!(V, 4, strings(4));
        (panics(|| v.insert(5, String::new())), panics(|| v.insert(9, String::new())), v.capacity())
    });
}

#[test]
fn vec64_macro_evaluates_each_element_once() {
    let mut calls = 0;
    let mut next = || {
        calls += 1;
        calls
    };
    let v = vec64![next(), next(), next()];
    assert_eq!((&v[..], v.capacity()), (&[1, 2, 3][..], 3));
    let bits = vec64![bool next() == 4, next() == 0, next() == 6];
    assert_eq!(bits[..], [0b101]);
    assert_eq!(calls, 6);
}

/// Compares moving a splice into `$out` with `Vec`, for every range, after
/// consuming elements from each end. Covers fewer and more replacements than
/// removed elements, with and without space for them.
macro_rules! splice_into {
    ($source:expr, |$splice:ident, $V:ident| $out:expr) => {
        for range in ranges(10) {
            for (count, spare) in [(0, 0), (3, 0), (3, 8), (20, 0), (20, 30)] {
                for (front, back) in [(0, 0), (1, 0), (0, 2), (2, 1), (10, 10)] {
                    same!($V => {
                        let mut v = filled!($V, 10 + spare, $source.take(10));
                        let mut $splice = v.splice(range.clone(), $source.skip(10).take(count));
                        let used = (
                            $splice.by_ref().take(front).collect::<Vec<_>>(),
                            $splice.by_ref().rev().take(back).collect::<Vec<_>>(),
                        );
                        let hint = $splice.size_hint();
                        assert_eq!(hint, ($splice.len(), Some($splice.len())));
                        let out = $out;
                        let state = (v.to_vec(), v.capacity());
                        // The source remains usable once the tail is in place.
                        v.extend($source.take(2));
                        (used, hint, out.to_vec(), state, v.to_vec())
                    });
                }
            }
        }
    };
}

/// Runs `splice_into!` for element types with and without drop logic, including
/// zero-sized and over-aligned ones.
macro_rules! splice_every_type_into {
    (|$splice:ident, $V:ident| $out:expr) => {
        splice_into!((0..40).map(|i| i as u8), |$splice, $V| $out);
        splice_into!((0..40).map(|i| i as u64), |$splice, $V| $out);
        splice_into!((0..40).map(|i| (i as u8, i as u64)), |$splice, $V| $out);
        splice_into!((0..40).map(|_| ()), |$splice, $V| $out);
        splice_into!(strings(40), |$splice, $V| $out);
        splice_into!(strings(40).map(Aligned), |$splice, $V| $out);
    };
}

#[test]
fn collect_and_extend_from_splice_match_std() {
    splice_every_type_into!(|splice, V| splice.collect::<V<_>>());
    splice_every_type_into!(|splice, V| splice.collect::<Vec<_>>());
    splice_every_type_into!(|splice, V| splice.map(|x| (x, 1u8)).collect::<V<_>>());
    splice_every_type_into!(|splice, V| splice.rev().collect::<V<_>>());
    // An empty target, one that is exactly full, and one with space to spare.
    for (len, capacity) in [(0, 0), (5, 5), (2, 30)] {
        splice_into!((0..40).map(|i| i as u64), |splice, V| {
            let mut out = filled!(V, capacity, 0..len as u64);
            out.extend(splice);
            out
        });
        splice_into!(strings(40), |splice, V| {
            let mut out = filled!(V, capacity, strings(len));
            out.extend(splice);
            out
        });
    }
    splice_every_type_into!(|splice, V| {
        let (mut splice, mut out) = (splice, V::with_capacity(20));
        out.extend(splice.by_ref());
        assert_eq!(splice.len(), 0);
        out
    });
}

#[test]
fn every_way_to_consume_a_splice_matches_std() {
    macro_rules! consume {
        ($panic_on:expr, $range:expr, |$splice:ident, $log:ident| $op:expr) => {
            same!(V => tracked_state!(V, $panic_on, |v, $log| {
                let new = tracked(4, None, &$log).map(|mut t| { t.id += 100; t });
                #[allow(unused_mut)]
                let mut $splice = v.splice($range.clone(), new);
                $op
            }));
        };
    }
    for range in ranges(10) {
        for panic_on in [None, Some(3), Some(5)] {
            consume!(panic_on, range, |s, _log| drop(s.nth(1)));
            consume!(panic_on, range, |s, _log| drop(s.nth_back(1)));
            consume!(panic_on, range, |s, _log| drop(s.nth(99)));
            consume!(panic_on, range, |s, _log| drop(s.last()));
            consume!(panic_on, range, |s, log| {
                let count = s.count();
                log.borrow_mut().push(1000 + count);
            });
            consume!(panic_on, range, |s, log| {
                let sum = s.fold(0, |sum, t| sum + t.id);
                log.borrow_mut().push(1000 + sum);
            });
            consume!(panic_on, range, |s, log| {
                let out: V<_> = s.collect();
                log.borrow_mut().push(1000 + out.len());
            });
        }
        // A panic while the iterator runs its own loop.
        for stop in [0, 1, 4] {
            consume!(None, range, |s, _log| s.for_each(|t| assert!(t.id < stop, "stop")));
            consume!(None, range, |s, _log| s.rev().for_each(|t| assert!(t.id > stop, "stop")));
            consume!(None, range, |s, _log| {
                drop(s.map(|t| { assert!(t.id < stop, "stop"); t }).collect::<V<_>>())
            });
        }
    }
}

#[test]
fn a_panic_while_folding_a_splice_of_numbers_matches_std() {
    for range in ranges(10) {
        for stop in [0, 1, 2, 99] {
            same!(V => {
                let mut v = filled!(V, 12, 0..10u64);
                let mut seen = Vec::new();
                let panicked = panics(|| {
                    v.splice(range.clone(), 100..104).for_each(|x| {
                        assert!(seen.len() < stop, "stop");
                        seen.push(x);
                    })
                });
                (panicked, seen, v.to_vec(), v.capacity())
            });
            // The replacements panic once the removed elements have been collected.
            same!(V => {
                let mut v = filled!(V, 12, 0..10u64);
                let new = (100..108u64).inspect(|x| assert!(*x < 100 + stop as u64, "stop"));
                let panicked = panics(|| v.splice(range.clone(), new).collect::<V<_>>());
                (panicked, v.to_vec(), v.capacity())
            });
        }
    }
}

#[test]
fn a_splice_can_supply_the_replacements_of_another() {
    for outer in ranges(10) {
        for inner in ranges(10) {
            same!(V => {
                let mut source = filled!(V, 10, 100..110u64);
                let mut v = filled!(V, 10, 0..10u64);
                let removed = {
                    let new = source.splice(inner.clone(), [7, 8]);
                    v.splice(outer.clone(), new).collect::<V<_>>()
                };
                (removed.to_vec(), v.to_vec(), source.to_vec())
            });
        }
    }
}

#[test]
fn a_panic_while_reserving_for_a_splice_keeps_every_element() {
    thread_local!(static DROPS: RefCell<usize> = const { RefCell::new(0) });
    struct Counted;
    impl Drop for Counted {
        fn drop(&mut self) {
            DROPS.with(|d| *d.borrow_mut() += 1);
        }
    }
    let mut v = filled!(Vec64, 0, (0..9).map(|_| Counted));
    // Zero-sized elements allow the length to approach its limit.
    let start = usize::MAX - 1;
    let mut full = mem::ManuallyDrop::new(Vec64::<Counted>::new());
    unsafe { full.set_len(start) };
    assert!(panics(|| full.extend(v.splice(2..6, []))));
    // Each removed element is either dropped or in `full`.
    assert_eq!(v.len(), 5);
    assert_eq!(DROPS.with(|d| *d.borrow()) + (full.len() - start), 4);
}

#[test]
fn large_splices_move_between_allocations() {
    fn check<T: Clone + Debug + PartialEq>(item: impl Fn(usize) -> T) {
        let n = if cfg!(miri) { 300 } else { 300_000 };
        let source: Vec<T> = (0..n).map(&item).collect();
        for count in [0, 5, n - 20, n + 50] {
            let new: Vec<T> = (0..count).map(|i| item(i + 7)).collect();
            let mut v: Vec64<T> = source.iter().cloned().collect();
            let mut out: Vec64<T> = vec64![item(1); 3];
            out.extend(v.splice(10..n - 10, new.iter().cloned()));
            assert_eq!(out[3..], source[10..n - 10]);
            assert_eq!(v[..10], source[..10]);
            assert_eq!(v[10..10 + count], new[..]);
            assert_eq!(v[10 + count..], source[n - 10..]);
            assert_eq!((v.as_ptr() as usize % 64, out.as_ptr() as usize % 64), (0, 0));
        }
    }
    check(|i| i as u8);
    check(|i| i as u64);
    check(|i| i.to_string());
}

#[test]
fn vectors_from_arrays_match_std() {
    macro_rules! check {
        ($($array:expr),+ $(,)?) => {$(
            same!(V => { let v = V::from($array); (v.to_vec(), v.capacity()) });
            same!(V => { let v = V::from(&$array); (v.to_vec(), v.capacity()) });
            same!(V => { let v = V::from(&mut $array); (v.to_vec(), v.capacity()) });
        )+};
    }
    check!(
        [0u8; 0],
        [1u8, 2, 3],
        [7u64; 1000],
        [(); 9],
        [String::from("a"), String::from("b")],
        [Aligned(String::from("c"))],
    );
    assert_eq!(Vec64::from([1u8; 3]).as_ptr() as usize % 64, 0);

    // Each element moves into the vector without being dropped.
    let log = Rc::new(RefCell::new(vec![]));
    let array = [0, 1, 2].map(|id| Tracked { id, panics: false, log: log.clone() });
    let v: Vec64<Tracked> = array.into();
    assert!(log.borrow().is_empty());
    drop(v);
    assert_eq!(log.take(), [0, 1, 2]);
}

#[test]
fn comparisons_and_hashes_match_slices() {
    let lists: [&[u8]; 6] = [&[], &[0], &[1], &[1, 2], &[1, 3], &[2]];
    let hasher = RandomState::new();
    for a in lists {
        let v = Vec64::from(a);
        assert_eq!(hasher.hash_one(&v), hasher.hash_one(a));
        assert_eq!(hasher.hash_one(&v), hasher.hash_one(a.to_vec()));
        for b in lists {
            let other = Vec64::from(b);
            assert_eq!(v.cmp(&other), a.cmp(b));
            assert_eq!(v.partial_cmp(&other), a.partial_cmp(b));
            assert_eq!((v == other, v == b, a == other), (a == b, a == b, a == b));
        }
    }
    let nan = vec64![f64::NAN];
    assert!(nan != nan.clone() && nan.partial_cmp(&nan).is_none());

    // Lookups accept a slice, through `Borrow<[T]>`.
    let map = HashMap::from([(vec64![1, 2], "a"), (vec64![3], "b")]);
    assert_eq!((map[&[1, 2][..]], map[&vec64![3]]), ("a", "b"));
}

#[test]
fn cow_and_box_conversions_match_std() {
    let v = vec64![String::from("a"), String::from("b")];
    let borrowed = Cow::from(&v);
    assert!(matches!(borrowed, Cow::Borrowed(s) if s.as_ptr() == v.as_ptr()));
    assert_eq!(Vec64::from(borrowed), v);
    assert_eq!(Vec64::from(v.to_vec().into_boxed_slice()), v);

    let pointer = v.as_ptr();
    let boxed: Box<[String], Vec64Alloc> = v.into();
    assert_eq!(boxed.as_ptr(), pointer);
    assert_eq!(boxed[..], ["a", "b"]);
}

/// std provides these methods for custom allocators on nightly.
#[cfg(allocator_nightly)]
#[test]
fn converted_vectors_provide_nightly_methods() {
    let v: Vec64<u32> = (0..10).collect();
    let pointer = v.as_ptr();
    let mut vec: Vec<u32, Vec64Alloc> = v.into();
    assert!(vec.drain(..2).eq([0, 1]));
    assert!(vec.splice(..1, [20, 21]).eq([2]));
    assert!(vec.extract_if(.., |x| *x % 2 == 1).eq([21, 3, 5, 7, 9]));
    let v = Vec64::from(vec);
    assert_eq!(v, [20, 4, 6, 8]);
    assert_eq!(v.as_ptr(), pointer);
}
