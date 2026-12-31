//! Predicate-based removal for [`Vec64`].

use std::fmt::{self, Debug, Formatter};
use std::ops::Range;
use std::ptr::{self, NonNull};
use std::slice;

use crate::Vec64Alloc;
use crate::vec64::cvec::{CVec, CVecAlloc};

/// Iterator over the elements removed by [`CVec::extract_if`].
///
/// `next` applies the filter until an element is selected.
/// Dropping the iterator closes the gaps and retains unvisited elements.
#[must_use = "iterators do nothing unless consumed. Use `retain_mut` or \
    `extract_if().for_each(drop)` to remove and discard elements"]
pub struct ExtractIf<'a, T, F, A: CVecAlloc = Vec64Alloc> {
    vec: &'a mut CVec<T, A>,
    /// Pointer to the first element of the vector, which does not reallocate
    /// while it is borrowed here.
    base: NonNull<T>,
    /// Index of the next element to inspect.
    idx: usize,
    /// End of the range to inspect. At most `old_len`.
    end: usize,
    /// Number of elements removed.
    del: usize,
    /// Length of the vector before any removal.
    old_len: usize,
    pred: F,
}

// SAFETY: `base` points into the vector that is exclusively borrowed by `vec`, and
// provides the same access.
unsafe impl<T: Send, F: Send, A: CVecAlloc> Send for ExtractIf<'_, T, F, A> {}
// SAFETY: shared access permits neither mutation of the vector nor invocation
// of the predicate.
unsafe impl<T: Sync, F: Sync, A: CVecAlloc> Sync for ExtractIf<'_, T, F, A> {}

impl<'a, T, F, A: CVecAlloc> ExtractIf<'a, T, F, A> {
    /// Starts filtering `range`, which must be within the bounds of `vec`.
    pub(super) fn new(vec: &'a mut CVec<T, A>, range: Range<usize>, pred: F) -> Self {
        let old_len = vec.len();
        debug_assert!(range.start <= range.end && range.end <= old_len);
        // The zero length excludes moved-from elements from the vector if the
        // iterator is leaked.
        // SAFETY: zero never exceeds the capacity.
        unsafe { vec.set_len(0) };
        ExtractIf { base: vec.ptr, vec, idx: range.start, end: range.end, del: 0, old_len, pred }
    }
}

impl<T, F, A: CVecAlloc> Iterator for ExtractIf<'_, T, F, A>
where
    F: FnMut(&mut T) -> bool,
{
    type Item = T;

    fn next(&mut self) -> Option<T> {
        while self.idx < self.end {
            let index = self.idx;
            // SAFETY: `index < end <= old_len`, and each element is visited once.
            let current = unsafe { &mut *self.base.as_ptr().add(index) };
            let removed = (self.pred)(current);
            // Advance the index after the filter returns, to retain the current
            // element if the filter panics.
            self.idx += 1;
            if removed {
                self.del += 1;
                // SAFETY: the element is not accessed again after this read.
                return Some(unsafe { ptr::read(current) });
            } else if self.del > 0 {
                // SAFETY: at least one element has been removed, therefore the
                // destination is a vacant slot before the current element.
                unsafe {
                    let gap = self.base.as_ptr().add(index - self.del);
                    ptr::copy_nonoverlapping(current, gap, 1);
                }
            }
        }
        None
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (0, Some(self.end - self.idx))
    }
}

impl<T, F, A: CVecAlloc> Drop for ExtractIf<'_, T, F, A> {
    fn drop(&mut self) {
        // SAFETY: elements from `idx` onwards have not been visited and are
        // initialised. After the move, all retained elements are contiguous.
        unsafe {
            if self.del > 0 {
                let base = self.base.as_ptr();
                ptr::copy(
                    base.add(self.idx),
                    base.add(self.idx - self.del),
                    self.old_len - self.idx,
                );
            }
            self.vec.set_len(self.old_len - self.del);
        }
    }
}

impl<T: Debug, F, A: CVecAlloc> Debug for ExtractIf<'_, T, F, A> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let base = self.base.as_ptr();
        // SAFETY: the first `idx - del` elements are retained, and those from
        // `idx` onwards have not been visited.
        let (retained, unvisited) = unsafe {
            (
                slice::from_raw_parts(base, self.idx - self.del),
                slice::from_raw_parts(base.add(self.idx), self.old_len - self.idx),
            )
        };
        let (remainder, skipped_tail) = unvisited.split_at(self.end - self.idx);
        f.debug_struct("ExtractIf")
            .field("retained", &retained)
            .field("remainder", &remainder)
            .field("skipped_tail", &skipped_tail)
            .finish_non_exhaustive()
    }
}
