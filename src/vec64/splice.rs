//! Splicing iterator for [`Vec64`], with the behaviour of `std::vec::Splice`.

use std::fmt::{self, Debug, Formatter};
#[cfg(trusted_len)]
use std::iter::TrustedLen;
use std::mem;
use std::ops::Range;
use std::ptr::{self, NonNull};
use std::slice;

use super::Vec64;
use super::methods::LengthGuard;

/// Iterator over the elements removed by [`Vec64::splice`].
///
/// Dropping the iterator removes any elements that were not yielded, and
/// inserts the replacements in their position.
pub struct Splice<'a, I: Iterator> {
    drain: RemovedRange<'a, I::Item>,
    replace_with: I,
}

impl<'a, I: Iterator> Splice<'a, I> {
    #[inline]
    pub(super) fn new(drain: RemovedRange<'a, I::Item>, replace_with: I) -> Self {
        Splice { drain, replace_with }
    }
}

impl<I: Iterator + Debug> Debug for Splice<'_, I>
where
    I::Item: Debug,
{
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("Splice")
            .field("drain", &self.drain)
            .field("replace_with", &self.replace_with)
            .finish()
    }
}

impl<I: Iterator> Iterator for Splice<'_, I> {
    type Item = I::Item;

    #[inline]
    fn next(&mut self) -> Option<I::Item> {
        self.drain.next()
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.drain.size_hint()
    }

    #[inline]
    fn fold<B, F: FnMut(B, I::Item) -> B>(mut self, init: B, mut f: F) -> B {
        if !mem::needs_drop::<I::Item>() {
            // Nothing has to be dropped if `f` panics. The remaining elements can
            // therefore leave the iterator together, which allows the compiler to
            // vectorise the loop.
            let removed = mem::take(&mut self.drain.iter);
            // SAFETY: each element is read once, and is excluded from the vector.
            return removed.fold(init, |acc, element| f(acc, unsafe { ptr::read(element) }));
        }
        let mut acc = init;
        while let Some(element) = self.next() {
            acc = f(acc, element);
        }
        acc
    }
}

// SAFETY: `size_hint` returns the exact number of remaining elements, which come
// from a slice.
#[cfg(trusted_len)]
unsafe impl<I: Iterator> TrustedLen for Splice<'_, I> {}

impl<I: Iterator> DoubleEndedIterator for Splice<'_, I> {
    #[inline]
    fn next_back(&mut self) -> Option<I::Item> {
        self.drain.next_back()
    }
}

impl<I: Iterator> ExactSizeIterator for Splice<'_, I> {}

impl<I: Iterator> Drop for Splice<'_, I> {
    fn drop(&mut self) {
        self.drain.by_ref().for_each(drop);
        // The vector can reallocate below. An empty slice replaces the iterator
        // and prevents it from referring to freed memory.
        self.drain.iter = [].iter();

        // SAFETY: the vector is exclusively borrowed by `drain`, and every
        // element between its length and the tail has been moved out.
        unsafe {
            if self.drain.tail_len == 0 {
                self.drain.vec.as_mut().extend(self.replace_with.by_ref());
                return;
            }

            // Fill the gap left by the removed elements.
            if !self.drain.fill(&mut self.replace_with) {
                return;
            }

            // Move the tail once for the minimum number of replacements left.
            let (lower_bound, _) = self.replace_with.size_hint();
            if lower_bound > 0 {
                self.drain.move_tail(lower_bound);
                if !self.drain.fill(&mut self.replace_with) {
                    return;
                }
            }

            // Collect any remaining replacements to establish their number.
            // Nothing is allocated here when the lower bound was accurate.
            let mut collected = self.replace_with.by_ref().collect::<Vec<I::Item>>().into_iter();
            if collected.len() > 0 {
                self.drain.move_tail(collected.len());
                let filled = self.drain.fill(&mut collected);
                debug_assert!(filled);
                debug_assert_eq!(collected.len(), 0);
            }
        }
        // `RemovedRange` moves the tail into its final position and restores the
        // length.
    }
}

impl<T> RemovedRange<'_, T> {
    /// Fills the gap before the tail with elements from `replace_with`.
    ///
    /// Returns `true` if the whole gap was filled, and `false` if the
    /// replacements ran out first.
    ///
    /// # Safety
    /// Every element between the length of the vector and the tail must have
    /// been moved out.
    unsafe fn fill<I: Iterator<Item = T>>(&mut self, replace_with: &mut I) -> bool {
        // SAFETY: the vector is exclusively borrowed by the iterator.
        let vec: &mut Vec64<T> = unsafe { self.vec.as_mut() };
        let base = vec.as_mut_ptr();
        // The guard retains the replacements written before any panic in
        // `replace_with`.
        let mut guard = LengthGuard { len: vec.len, target: &mut vec.len };
        while guard.len < self.tail_start {
            let Some(element) = replace_with.next() else {
                return false;
            };
            // SAFETY: the slot is inside the allocation, before the tail, and is
            // vacant.
            unsafe { base.add(guard.len).write(element) };
            guard.len += 1;
        }
        true
    }

    /// Moves the tail to the right by `additional` elements, growing the
    /// allocation when required.
    ///
    /// # Safety
    /// The iterator must not refer to any remaining elements, as the
    /// allocation can move.
    unsafe fn move_tail(&mut self, additional: usize) {
        // SAFETY: the vector is exclusively borrowed by the iterator, and the
        // tail ends inside the allocation.
        unsafe {
            let vec = self.vec.as_mut();
            vec.reserve_from(self.tail_start + self.tail_len, additional);
            let base = vec.as_mut_ptr();
            let new_tail_start = self.tail_start + additional;
            base.add(self.tail_start).copy_to(base.add(new_tail_start), self.tail_len);
            self.tail_start = new_tail_start;
        }
    }
}

/// Iterator over the elements that a [`Splice`] removes.
///
/// `Splice` fills the gap and moves the tail while this iterator is in use, which
/// requires access to its fields. Dropping it removes any elements that were not
/// yielded and moves the tail into place.
pub(super) struct RemovedRange<'a, T> {
    /// Index of the tail to preserve.
    tail_start: usize,
    /// Length of the tail.
    tail_len: usize,
    /// Remaining elements to remove.
    iter: slice::Iter<'a, T>,
    vec: NonNull<Vec64<T>>,
}

// SAFETY: `RemovedRange` has shared access to its elements through `&self`, and
// has exclusive access to the vector for `'a`.
unsafe impl<T: Sync> Sync for RemovedRange<'_, T> {}
// SAFETY: sending the iterator moves the remaining elements with it.
unsafe impl<T: Send> Send for RemovedRange<'_, T> {}

impl<'a, T> RemovedRange<'a, T> {
    /// Starts removing `range`, which must be within the bounds of `vec`.
    #[inline]
    pub(super) fn new(vec: &'a mut Vec64<T>, range: Range<usize>) -> Self {
        let len = vec.len();
        debug_assert!(range.start <= range.end && range.end <= len);
        // The shorter length excludes moved-from elements from the vector if
        // the iterator is leaked.
        // SAFETY: the range is in bounds, and its elements are initialised.
        unsafe {
            vec.set_len(range.start);
            let removed =
                slice::from_raw_parts(vec.as_ptr().add(range.start), range.end - range.start);
            RemovedRange {
                tail_start: range.end,
                tail_len: len - range.end,
                iter: removed.iter(),
                vec: NonNull::from(vec),
            }
        }
    }
}

impl<T: Debug> Debug for RemovedRange<'_, T> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Drain").field(&self.iter.as_slice()).finish()
    }
}

impl<T> Iterator for RemovedRange<'_, T> {
    type Item = T;

    #[inline]
    fn next(&mut self) -> Option<T> {
        // SAFETY: each element is yielded once, and is excluded from the vector.
        self.iter.next().map(|element| unsafe { ptr::read(element) })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.iter.size_hint()
    }
}

impl<T> DoubleEndedIterator for RemovedRange<'_, T> {
    #[inline]
    fn next_back(&mut self) -> Option<T> {
        // SAFETY: each element is yielded once, and is excluded from the vector.
        self.iter.next_back().map(|element| unsafe { ptr::read(element) })
    }
}

impl<T> ExactSizeIterator for RemovedRange<'_, T> {}

impl<T> Drop for RemovedRange<'_, T> {
    fn drop(&mut self) {
        /// Moves the tail into place and restores the length, including while
        /// unwinding.
        struct RestoreTail<'r, 'a, T>(&'r mut RemovedRange<'a, T>);

        impl<T> Drop for RestoreTail<'_, '_, T> {
            fn drop(&mut self) {
                if self.0.tail_len == 0 {
                    return;
                }
                // SAFETY: the vector is exclusively borrowed by the iterator.
                // The tail is initialised, and everything between the length
                // and the tail has been moved out or dropped.
                unsafe {
                    let vec = self.0.vec.as_mut();
                    let start = vec.len();
                    let tail = self.0.tail_start;
                    if tail != start {
                        let base = vec.as_mut_ptr();
                        ptr::copy(base.add(tail), base.add(start), self.0.tail_len);
                    }
                    vec.set_len(start + self.0.tail_len);
                }
            }
        }

        let iter = mem::take(&mut self.iter);
        let remaining = iter.len();
        let mut vec = self.vec;

        if mem::size_of::<T>() == 0 {
            // Zero-sized elements have no position, and dropping the right
            // number of them is sufficient.
            // SAFETY: the vector is exclusively borrowed by the iterator, and
            // `remaining + tail_len` elements have not been yielded.
            unsafe {
                let vec = vec.as_mut();
                let start = vec.len();
                vec.set_len(start + remaining + self.tail_len);
                vec.truncate(start + self.tail_len);
            }
            return;
        }

        let _guard = RestoreTail(self);

        if remaining == 0 {
            return;
        }

        // `Splice` replaces `iter` with an empty slice from outside
        // the allocation. The offset is therefore only computed when elements
        // remain.
        let first = iter.as_slice().as_ptr();
        // SAFETY: the remaining elements are initialised and inside the
        // allocation. The pointer is derived from the vector again, because
        // the one from `iter` does not permit mutation.
        unsafe {
            let base = vec.as_mut().as_mut_ptr();
            let offset = first.offset_from_unsigned(base);
            ptr::drop_in_place(ptr::slice_from_raw_parts_mut(base.add(offset), remaining));
        }
    }
}
