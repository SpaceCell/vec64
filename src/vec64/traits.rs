//! Element-wise comparisons, hashing and conversions for [`CVec`].

use std::alloc::Global;
use std::borrow::Cow;
use std::cmp::Ordering;
use std::hash::{Hash, Hasher};

use super::cvec::{CVec, CVecAlloc};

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
    [A: CVecAlloc, B: CVecAlloc] CVec<T, A>, CVec<U, B>;
    [A: CVecAlloc] CVec<T, A>, [U];
    [A: CVecAlloc] CVec<T, A>, &[U];
    [A: CVecAlloc] CVec<T, A>, &mut [U];
    [A: CVecAlloc, const N: usize] CVec<T, A>, [U; N];
    [A: CVecAlloc, const N: usize] CVec<T, A>, &[U; N];
    [A: CVecAlloc] CVec<T, A>, Cow<'_, [U]> where U: Clone;
    [A: CVecAlloc] [T], CVec<U, A>;
    [A: CVecAlloc] &[T], CVec<U, A>;
    [A: CVecAlloc] &mut [T], CVec<U, A>;
    [A: CVecAlloc] Cow<'_, [T]>, CVec<U, A> where T: Clone;
    [] CVec<T, Global>, Vec<U>;
    [] Vec<T>, CVec<U, Global>;
}

impl<T: Eq, A: CVecAlloc> Eq for CVec<T, A> {}

/// Compares the elements in order, as slices do.
impl<T: PartialOrd, A: CVecAlloc> PartialOrd for CVec<T, A> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        self[..].partial_cmp(&other[..])
    }
}

/// Compares the elements in order, as slices do.
impl<T: Ord, A: CVecAlloc> Ord for CVec<T, A> {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self[..].cmp(&other[..])
    }
}

/// Matches the hash of a slice, which `Borrow<[T]>` requires.
impl<T: Hash, A: CVecAlloc> Hash for CVec<T, A> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self[..].hash(state);
    }
}

/// Copies the elements, for iterators over references.
impl<'a, T: Copy + 'a, A: CVecAlloc> Extend<&'a T> for CVec<T, A> {
    #[inline]
    fn extend<I: IntoIterator<Item = &'a T>>(&mut self, iter: I) {
        self.extend(iter.into_iter().copied());
    }
}

impl<'a, T: Clone, A: CVecAlloc> From<Cow<'a, [T]>> for CVec<T, A>
where
    Self: From<Vec<T>>,
{
    #[inline]
    fn from(s: Cow<'a, [T]>) -> Self {
        match s {
            Cow::Borrowed(slice) => <Self as From<&[T]>>::from(slice),
            Cow::Owned(vec) => Self::from(vec),
        }
    }
}

/// Borrows the elements without copying them.
impl<'a, T: Clone, A: CVecAlloc> From<&'a CVec<T, A>> for Cow<'a, [T]> {
    #[inline]
    fn from(v: &'a CVec<T, A>) -> Self {
        Cow::Borrowed(v.as_slice())
    }
}

impl<T, A: CVecAlloc> From<Box<[T]>> for CVec<T, A>
where
    Self: From<Vec<T>>,
{
    #[inline]
    fn from(s: Box<[T]>) -> Self {
        Self::from(s.into_vec())
    }
}

/// Converts without copying when there is no unused capacity.
impl<T, A: CVecAlloc> From<CVec<T, A>> for Box<[T], A> {
    #[inline]
    fn from(v: CVec<T, A>) -> Self {
        v.into_boxed_slice()
    }
}
