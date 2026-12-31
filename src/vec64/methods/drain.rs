//! Draining iterator for [`Vec64`], with the behaviour of `std::vec::Drain`.
//!
//! ## Structure
//! - [`Drain`]: std's own by-value iterator, over the drained elements in place
//! - [`TailGuard`]: moves the tail into place once the iterator is dropped
//! - [`DrainedRange`]: provides the drained elements as a block of memory
//!
//! ## Context
//! std extends and collects faster from iterators that implement the unstable
//! `TrustedLen` trait. Its `vec::IntoIter` implements the trait with every
//! allocator, and adapters such as `map` keep it. Draining through that iterator
//! provides the same speed on stable Rust.

use std::alloc::{AllocError, Allocator, Layout};
use std::any::TypeId;
use std::cell::Cell;
use std::marker::PhantomData;
use std::mem;
use std::ops::Range;
use std::ptr::{self, NonNull};

use crate::vec64::{IntoIter, Vec64};

/// Iterator over the elements removed by [`Vec64::drain`].
///
/// Alias for `std::vec::IntoIter<T, TailGuard<'a, T>>`. The allocator parameter
/// of that type is only accepted on nightly Rust, whereas this alias is also
/// available on stable.
///
/// Dropping the iterator removes any elements that were not yielded and moves
/// the tail into place.
pub type Drain<'a, T> = <Vec<T, TailGuard<'a, T>> as IntoIterator>::IntoIter;

/// Restores the source vector when a [`Drain`] is dropped.
///
/// This is the allocator parameter of the iterator, which places it after the
/// remaining elements in drop order. The elements stay in the memory of the
/// source vector, and this type never provides or frees any memory.
pub struct TailGuard<'a, T> {
    /// Source vector, with its length set to the start of the drained range.
    vec: NonNull<Vec64<T>>,
    /// Index of the tail to preserve.
    tail_start: usize,
    /// Length of the tail.
    tail_len: usize,
    borrow: PhantomData<&'a T>,
}

// SAFETY: the guard has exclusive access to the source vector for `'a`, and
// sending it moves access to the elements in the tail.
unsafe impl<T: Send> Send for TailGuard<'_, T> {}
// SAFETY: `&TailGuard` provides no access to the source vector.
unsafe impl<T: Sync> Sync for TailGuard<'_, T> {}

// SAFETY: `allocate` never succeeds, and the block from the equivalent
// `DrainedRange` stays valid until the guard is dropped, as the guard has
// exclusive access to the source vector. No method unwinds, including `drop`.
unsafe impl<T> Allocator for TailGuard<'_, T> {
    #[inline]
    fn allocate(&self, _layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        Err(AllocError)
    }

    #[inline]
    unsafe fn deallocate(&self, _ptr: NonNull<u8>, _layout: Layout) {}
}

impl<T> Drop for TailGuard<'_, T> {
    #[inline]
    fn drop(&mut self) {
        // SAFETY: the source vector is exclusively borrowed for `'a`. The tail is
        // initialised, and everything between the length and the tail has been
        // moved out or dropped, as collections release their memory before dropping
        // their allocator.
        unsafe {
            let vec = self.vec.as_mut();
            let start = vec.len;
            if self.tail_len > 0 && self.tail_start != start {
                let base = vec.as_mut_ptr();
                ptr::copy(base.add(self.tail_start), base.add(start), self.tail_len);
            }
            vec.len = start + self.tail_len;
        }
    }
}

/// Allocator that provides the memory of a drained range once.
///
/// `Vec::from_raw_parts_in` requires memory that was returned by its allocator,
/// or by an equivalent one. Each `DrainedRange` is equivalent to the
/// [`TailGuard`] for the same range, in the sense defined by [`Allocator`]. They
/// both leave the memory in place when it is deallocated.
struct DrainedRange<'a> {
    block: Cell<Option<NonNull<u8>>>,
    layout: Layout,
    borrow: PhantomData<&'a ()>,
}

// SAFETY: the block is returned once, for the layout that it has. It is part of
// a vector that is exclusively borrowed for `'a`, and is therefore valid until
// this allocator and the equivalent `TailGuard` are dropped. No method unwinds.
unsafe impl Allocator for DrainedRange<'_> {
    #[inline]
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        if layout != self.layout {
            return Err(AllocError);
        }
        let block = self.block.take().ok_or(AllocError)?;
        Ok(NonNull::slice_from_raw_parts(block, layout.size()))
    }

    #[inline]
    unsafe fn deallocate(&self, _ptr: NonNull<u8>, _layout: Layout) {}
}

/// Starts draining `range`, which must be within the bounds of `vec`.
#[inline]
pub(super) fn drain_range<T>(vec: &mut Vec64<T>, range: Range<usize>) -> Drain<'_, T> {
    let len = vec.len();
    debug_assert!(range.start <= range.end && range.end <= len);
    let count = range.end - range.start;

    // SAFETY: the range is in bounds and its elements are initialised. The
    // pointer is aligned for `T`, and `count` elements fit in the allocation,
    // which means that their size cannot overflow.
    unsafe {
        // The shorter length excludes the drained elements and the tail from the
        // vector if the iterator is leaked.
        vec.set_len(range.start);
        let first = NonNull::new_unchecked(vec.as_mut_ptr().add(range.start));
        let layout = Layout::array::<T>(count).unwrap_unchecked();

        let source =
            DrainedRange { block: Cell::new(Some(first.cast())), layout, borrow: PhantomData };
        let block = source.allocate(layout).unwrap_unchecked();
        let guard = TailGuard {
            tail_start: range.end,
            tail_len: len - range.end,
            vec: NonNull::from(vec),
            borrow: PhantomData,
        };
        Vec::from_raw_parts_in(block.cast::<T>().as_ptr(), count, count, guard).into_iter()
    }
}

/// Returns `true` if `I` is a [`Drain`] over elements of type `T`.
#[inline]
pub(super) fn is_drain<T, I: Iterator<Item = T>>() -> bool {
    type_id::<I>() == type_id::<Drain<'_, T>>()
}

/// Returns the remaining elements of `iter` if it is a [`Drain`] or the by-value
/// iterator of a `Vec64`, which both have them in contiguous memory.
///
/// Optimised builds resolve the type at compile time, which leaves no check in
/// code that uses other iterators.
#[inline]
pub(in crate::vec64) fn remaining_slice<T, I: Iterator<Item = T>>(iter: &I) -> Option<&[T]> {
    let iter = &raw const *iter;
    // SAFETY: matching type IDs establish that `I` is the type in the condition
    // for some element type `U`, where `U` and `T` differ at most in lifetimes.
    // The `Item` of both iterators is `U`, and the bound requires it to be `T`,
    // therefore they are the same type including lifetimes. The lifetime of the
    // borrow in a `Drain` remains unknown. It is live for as long as `iter`, and
    // the result cannot outlive the reference to `iter`.
    unsafe {
        if type_id::<I>() == type_id::<IntoIter<T>>() {
            Some((*iter.cast::<IntoIter<T>>()).as_slice())
        } else if is_drain::<T, I>() {
            Some((*iter.cast::<Drain<'_, T>>()).as_slice())
        } else {
            None
        }
    }
}

/// Returns the `TypeId` of `T` with its lifetimes erased.
///
/// `TypeId::of` requires `T: 'static`, which excludes a `Drain` and elements
/// that contain references. Types that differ only in lifetimes have the same
/// ID here, and callers must establish the lifetimes by other means before
/// treating one type as the other.
#[inline]
fn type_id<T>() -> TypeId {
    trait Identify {
        fn id(&self) -> TypeId
        where
            Self: 'static;
    }

    impl<T> Identify for PhantomData<T> {
        #[inline]
        fn id(&self) -> TypeId
        where
            Self: 'static,
        {
            TypeId::of::<T>()
        }
    }

    let marker = PhantomData::<T>;
    let marker: &dyn Identify = &marker;
    // SAFETY: only the lifetime bound of the trait object changes, which has no
    // effect on its representation. `id` reads no data with that lifetime, and
    // a type ID does not depend on lifetimes.
    let marker = unsafe { mem::transmute::<&dyn Identify, &(dyn Identify + 'static)>(marker) };
    marker.id()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vec64;

    fn check<T, I: Iterator<Item = T>>(_: &I) -> bool {
        is_drain::<T, I>()
    }

    #[test]
    fn only_a_drain_of_a_vec64_is_recognised() {
        let mut v = vec64![1u64, 2, 3];
        assert!(check(&v.drain(1..)));
        assert!(!check(&v.drain(..).by_ref()));
        assert!(!check(&v.drain(..).map(|x| x)));
        assert!(!check(&v.drain(..).rev()));
        assert!(!check(&v.splice(.., [])));
        assert!(!check(&v.extract_if(.., |_| false)));
        assert!(!check(&vec64![1u64].into_iter()));
        assert!(!check(&vec![1u64].into_iter()));
        assert!(!check(&vec![1u64].drain(..)));
        assert!(!check(&(0..3u64)));
    }

    #[test]
    fn a_drain_with_borrowed_elements_is_recognised() {
        let text = String::from("borrowed");
        let mut v = vec64![text.as_str()];
        assert!(check(&v.drain(..)));
        assert!(!check(&v.drain(..).fuse()));
    }

    #[test]
    fn contiguous_iterators_provide_their_remaining_elements() {
        let text = [String::from("a"), String::from("b"), String::from("c")];
        let mut v: Vec64<&str> = text.iter().map(String::as_str).collect();
        let mut drain = v.drain(..);
        drain.next();
        assert_eq!(remaining_slice(&drain), Some(&["b", "c"][..]));
        drop(drain);
        let mut iter = vec64![1u64, 2, 3].into_iter();
        iter.next_back();
        assert_eq!(remaining_slice(&iter), Some(&[1, 2][..]));
        assert_eq!(remaining_slice(&vec![1u64].into_iter()), None);
        assert_eq!(remaining_slice(&(0..3u64)), None);
    }

    #[test]
    fn a_drained_range_provides_its_memory_once() {
        let mut memory = [0u32; 4];
        let layout = Layout::new::<[u32; 4]>();
        let first = NonNull::from(&mut memory).cast();
        let range =
            DrainedRange { block: Cell::new(Some(first)), layout, borrow: PhantomData };
        assert!(range.allocate(Layout::new::<u32>()).is_err());
        let block = range.allocate(layout).unwrap();
        assert_eq!((block.cast(), block.len()), (first, 16));
        assert!(range.allocate(layout).is_err());
    }
}
