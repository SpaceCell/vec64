//! Comparison and conversion traits for [`Vec64`], matching those of `Vec`.
//!
//! ## Details
//! - Comparisons and hashing use the elements only. A `Vec64` therefore compares
//!   and hashes the same as a slice, an array or a `Vec` with equal elements.
//! - `Cow<[T]>` and `Box<[T]>` contain memory from the global allocator, and
//!   converting them into a `Vec64` moves the elements to a new allocation.

use std::borrow::Cow;
use std::cmp::Ordering;
use std::hash::{Hash, Hasher};

use super::Vec64;
use crate::Vec64Alloc;

macro_rules! impl_partial_eq {
    ($([$($generics:tt)*] $lhs:ty, $rhs:ty $(where $bound:ident: Clone)?;)+) => {$(
        impl<T, U, $($generics)*> PartialEq<$rhs> for $lhs
        where
            T: PartialEq<U>,
            $($bound: Clone,)?
        {
            #[inline]
            fn eq(&self, other: &$rhs) -> bool {
                self[..] == other[..]
            }
        }
    )+};
}

impl_partial_eq! {
    [] Vec64<T>, Vec64<U>;
    [] Vec64<T>, [U];
    [] Vec64<T>, &[U];
    [] Vec64<T>, &mut [U];
    [const N: usize] Vec64<T>, [U; N];
    [const N: usize] Vec64<T>, &[U; N];
    [] Vec64<T>, Cow<'_, [U]> where U: Clone;
    [] [T], Vec64<U>;
    [] &[T], Vec64<U>;
    [] &mut [T], Vec64<U>;
    [] Cow<'_, [T]>, Vec64<U> where T: Clone;
}

impl<T: Eq> Eq for Vec64<T> {}

/// Compares the elements in order, as slices do.
impl<T: PartialOrd> PartialOrd for Vec64<T> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        self[..].partial_cmp(&other[..])
    }
}

/// Compares the elements in order, as slices do.
impl<T: Ord> Ord for Vec64<T> {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self[..].cmp(&other[..])
    }
}

/// Matches the hash of a slice, which `Borrow<[T]>` requires.
impl<T: Hash> Hash for Vec64<T> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self[..].hash(state);
    }
}

/// Copies the elements, for iterators over references.
impl<'a, T: Copy + 'a> Extend<&'a T> for Vec64<T> {
    #[inline]
    fn extend<I: IntoIterator<Item = &'a T>>(&mut self, iter: I) {
        self.extend(iter.into_iter().copied());
    }
}

impl<'a, T: Clone> From<Cow<'a, [T]>> for Vec64<T> {
    #[inline]
    fn from(s: Cow<'a, [T]>) -> Self {
        match s {
            Cow::Borrowed(slice) => Self::from(slice),
            Cow::Owned(vec) => Self::from(vec),
        }
    }
}

/// Borrows the elements without copying them.
impl<'a, T: Clone> From<&'a Vec64<T>> for Cow<'a, [T]> {
    #[inline]
    fn from(v: &'a Vec64<T>) -> Self {
        Cow::Borrowed(v.as_slice())
    }
}

impl<T> From<Box<[T]>> for Vec64<T> {
    #[inline]
    fn from(s: Box<[T]>) -> Self {
        Self::from(s.into_vec())
    }
}

/// Converts without copying when there is no unused capacity.
impl<T> From<Vec64<T>> for Box<[T], Vec64Alloc> {
    #[inline]
    fn from(v: Vec64<T>) -> Self {
        v.into_boxed_slice()
    }
}
