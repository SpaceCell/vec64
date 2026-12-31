//! # `Vec` methods for [`Vec64`]
//!
//! Provides the inherent methods of the standard library's `Vec` with the same
//! names, signatures and results.
//!
//! ## Structure
//! - `mod.rs`: the methods
//! - `drain.rs`, `extract_if.rs` and `splice.rs`: the iterators that the methods of
//!   the same name return
//!
//! ## Details
//! - Element access, `push` and `pop` operate on the fields of `Vec64`.
//! - Most other methods run std's own implementation through
//!   `as_custom_vec`.
//!   Methods that add elements reserve the space first, which lets the compiler
//!   keep the `Vec` in registers when it does not have to grow.
//! - `drain` returns std's `vec::IntoIter` over the drained elements in place.
//! - `splice` and `extract_if` return iterators defined in this crate, as std's
//!   versions store a reference to a real `Vec`.

use std::collections::TryReserveError;
use std::hint::assert_unchecked;
use std::mem::{self, ManuallyDrop, MaybeUninit};
use std::ops::{Bound, Range, RangeBounds};
use std::ptr::{self, NonNull};
use std::slice;

use super::Vec64;
use crate::Vec64Alloc;

mod drain;
mod extract_if;
mod splice;

pub(super) use drain::remaining_slice;
use drain::{drain_range, is_drain};
use splice::RemovedRange;

pub use drain::{Drain, TailGuard};
pub use extract_if::ExtractIf;
pub use splice::Splice;

/// Size in bytes from which a drain is appended with a loop in place of `memcpy`.
///
/// Allocators commonly return newly mapped memory from this size. glibc uses
/// `rep movsb` for these copies on some x86-64 processors, which is slower than a
/// loop when the copy is the first access to the target's pages.
const LOOP_COPY_MIN: usize = 128 * 1024;

/// Counts elements in a local variable, and sets the length of a vector when
/// dropped, including while unwinding.
struct SetLenOnDrop<'a> {
    pub(super) target: &'a mut usize,
    pub(super) len: usize,
}

impl Drop for SetLenOnDrop<'_> {
    #[inline]
    fn drop(&mut self) {
        *self.target = self.len;
    }
}

/// Resolves `range` against a length of `len`.
///
/// # Panics
/// Panics if the start is greater than the end, or the end is greater than `len`.
#[track_caller]
#[inline]
fn resolve_range<R: RangeBounds<usize>>(range: R, len: usize) -> Range<usize> {
    #[cold]
    #[inline(never)]
    #[track_caller]
    fn assert_failed(start: usize, end: usize, len: usize) -> ! {
        assert!(start <= end, "Vec64: range start ({start}) > end ({end})");
        panic!("Vec64: range end ({end}) > len ({len})");
    }

    let start = match range.start_bound() {
        Bound::Included(&start) => start,
        Bound::Excluded(&start) => start
            .checked_add(1)
            .expect("Vec64: the range start exceeds the maximum usize"),
        Bound::Unbounded => 0,
    };
    let end = match range.end_bound() {
        Bound::Included(&end) => end
            .checked_add(1)
            .expect("Vec64: the range end exceeds the maximum usize"),
        Bound::Excluded(&end) => end,
        Bound::Unbounded => len,
    };
    if start > end || end > len {
        assert_failed(start, end, len);
    }
    start..end
}

impl<T> Vec64<T> {
    /// Runs `operation` on the contents as a `Vec` that uses `Vec64Alloc`.
    ///
    /// The pointer, length and capacity are written back afterwards, including
    /// while unwinding. After a panic in a user closure or an element's destructor,
    /// the state is therefore the one that `Vec` documents.
    ///
    /// The pointer and capacity are only written if they changed. The compiler
    /// removes the comparison and both writes from code that cannot reallocate.
    #[inline]
    pub(super) fn as_custom_vec<R>(
        &mut self,
        operation: impl FnOnce(&mut Vec<T, Vec64Alloc>) -> R,
    ) -> R {
        // The `Vec` is a separate variable, which keeps references to `self` out
        // of the memory that std receives.
        struct WriteBack<'a, T> {
            vec: &'a mut ManuallyDrop<Vec<T, Vec64Alloc>>,
            target: &'a mut Vec64<T>,
            /// Pointer and capacity of `target` before the operation.
            initial: (NonNull<T>, usize),
        }

        impl<T> Drop for WriteBack<'_, T> {
            #[inline]
            fn drop(&mut self) {
                // SAFETY: the pointer of a `Vec` is never null.
                let ptr = unsafe { NonNull::new_unchecked(self.vec.as_mut_ptr()) };
                let cap = self.vec.capacity();
                if (ptr, cap) != self.initial {
                    self.target.ptr = ptr;
                    self.target.cap = cap;
                }
                self.target.len = self.vec.len();
            }
        }

        let initial = (self.ptr, self.cap);
        // SAFETY: the fields describe an allocation from `Vec64Alloc` in the
        // form that `Vec` expects. `ManuallyDrop` leaves ownership with `self`,
        // which is mutably borrowed until the fields are written back.
        let mut vec = ManuallyDrop::new(unsafe {
            Vec::from_raw_parts_in(self.ptr.as_ptr(), self.len, self.cap, Vec64Alloc::default())
        });
        let guard = WriteBack { vec: &mut vec, target: self, initial };
        operation(&mut *guard.vec)
    }

    /// Reserves capacity for at least `additional` more elements, and tells the
    /// compiler that the capacity is sufficient.
    #[inline]
    pub(super) fn reserve_room(&mut self, additional: usize) {
        let len = self.len;
        if additional > self.cap - len {
            // SAFETY: the condition above is the requirement of `grow`.
            unsafe { self.grow(additional) };
        }
        // SAFETY: `grow` returns once the capacity is sufficient, and panics or
        // aborts otherwise. It does not change the length.
        unsafe {
            assert_unchecked(self.len == len);
            assert_unchecked(additional <= self.cap - len);
            // std compares the length with the capacity when adding one element.
            assert_unchecked(additional == 0 || self.cap != len);
        }
    }

    /// Grows the allocation for at least `additional` more elements, with
    /// amortised growth.
    ///
    /// Inlining avoids a call in addition to the one that std makes. Neither passes
    /// a reference to `self`, which allows the compiler to keep the fields in
    /// registers across repeated operations.
    ///
    /// # Safety
    /// `additional` must exceed the spare capacity.
    #[cold]
    #[inline]
    unsafe fn grow(&mut self, additional: usize) {
        // SAFETY: the length is less than or equal to the capacity, and the caller
        // guarantees that growth is required.
        unsafe {
            assert_unchecked(additional > self.cap - self.len);
            self.reserve_from(self.len, additional);
        }
    }

    /// Grows the allocation for at least one more element, with amortised growth.
    ///
    /// # Safety
    /// The length must be equal to the capacity.
    #[inline]
    unsafe fn grow_one(&mut self) {
        // SAFETY: as for `reserve_from`, with every slot in use.
        let mut vec = ManuallyDrop::new(unsafe {
            Vec::from_raw_parts_in(
                self.ptr.as_ptr().cast::<MaybeUninit<T>>(),
                self.cap,
                self.cap,
                Vec64Alloc::default(),
            )
        });
        // Adding an uninitialised element grows a full `Vec` without another
        // function call in between.
        vec.push(MaybeUninit::uninit());
        // SAFETY: the pointer of a `Vec` is never null.
        self.ptr = unsafe { NonNull::new_unchecked(vec.as_mut_ptr().cast::<T>()) };
        self.cap = vec.capacity();
    }

    /// Appends the elements of `iter`, growing the allocation as required.
    ///
    /// The allocation grows by the remaining size hint each time it is full, which
    /// matches the capacity that std's `Vec` reaches.
    #[inline]
    pub(super) fn extend_desugared<I: Iterator<Item = T>>(&mut self, mut iter: I) {
        loop {
            // Fill the spare capacity, which has a fixed end.
            let (ptr, cap) = (self.ptr.as_ptr(), self.cap);
            let mut guard = SetLenOnDrop { len: self.len, target: &mut self.len };
            while guard.len < cap {
                let Some(element) = iter.next() else {
                    return;
                };
                // SAFETY: the length is less than the capacity.
                unsafe { ptr.add(guard.len).write(element) };
                guard.len += 1;
            }
            drop(guard);

            let Some(element) = iter.next() else {
                return;
            };
            // SAFETY: the loop above ends when there is no spare capacity, and
            // `grow` returns once there is space for another element.
            unsafe {
                self.grow(iter.size_hint().0.saturating_add(1));
                self.ptr.as_ptr().add(self.len).write(element);
            }
            self.len += 1;
        }
    }

    /// Appends the elements of an iterator that [`remaining_slice`] recognises,
    /// and does nothing for any other iterator.
    #[inline]
    pub(super) fn append_elements<I: Iterator<Item = T>>(&mut self, iter: I) {
        let Some(source) = remaining_slice(&iter) else {
            return;
        };
        let (source, count) = (source.as_ptr(), source.len());
        // SAFETY: the length is less than or equal to the capacity.
        unsafe { self.reserve_from(self.len, count) };
        if is_drain::<T, I>() && count * mem::size_of::<T>() >= LOOP_COPY_MIN {
            self.append_elements_in_loop(iter);
            return;
        }
        // SAFETY: the source elements are initialised, and there is space for them
        // after the current length. `iter` has exclusive access to its memory,
        // which is therefore separate from this vector. The elements are released from
        // `iter` below, and nothing can unwind before that.
        unsafe {
            ptr::copy_nonoverlapping(source, self.ptr.as_ptr().add(self.len), count);
            self.len += count;
        }
        iter.for_each(mem::forget);
    }

    /// Appends the elements of a large drain with std's element loop.
    ///
    /// Kept separate to allow the compiler to inline the path for small sizes.
    #[inline(never)]
    fn append_elements_in_loop<I: Iterator<Item = T>>(&mut self, iter: I) {
        self.as_custom_vec(|vec| vec.extend(iter.map(|element| element)));
    }

    /// Converts into a `Vec` that uses `Vec64Alloc`, without copying the elements.
    #[inline]
    pub(super) fn into_custom_vec(self) -> Vec<T, Vec64Alloc> {
        let (ptr, len, cap) = self.into_raw_parts();
        // SAFETY: ownership of the allocation moves from `self` to the `Vec`,
        // and the allocator is the one that `Vec64` uses.
        unsafe { Vec::from_raw_parts_in(ptr, len, cap, Vec64Alloc::default()) }
    }

    /// Reserves capacity for `used + additional` elements, preserving the
    /// contents of the first `used` slots.
    ///
    /// `Splice` uses this while the storage beyond the current length is still
    /// occupied by the tail.
    ///
    /// # Safety
    /// `used` must be less than or equal to the capacity.
    #[inline]
    pub(super) unsafe fn reserve_from(&mut self, used: usize, additional: usize) {
        if additional <= self.cap - used {
            return;
        }
        // SAFETY: `MaybeUninit<T>` has the same layout as `T` and is valid
        // without initialisation, which covers slots that have been moved from.
        let mut vec = ManuallyDrop::new(unsafe {
            Vec::from_raw_parts_in(
                self.ptr.as_ptr().cast::<MaybeUninit<T>>(),
                used,
                self.cap,
                Vec64Alloc::default(),
            )
        });
        vec.reserve(additional);
        // SAFETY: the pointer of a `Vec` is never null.
        self.ptr = unsafe { NonNull::new_unchecked(vec.as_mut_ptr().cast::<T>()) };
        self.cap = vec.capacity();
    }

    /// Creates a vector of `length` elements, where each one is the result of
    /// calling `f` with its index.
    #[inline]
    pub fn from_fn<F>(length: usize, f: F) -> Self
    where
        F: FnMut(usize) -> T,
    {
        (0..length).map(f).collect()
    }

    /// Creates a vector from a raw allocation, as [`Vec64::from_raw_parts`]
    /// does, using a `NonNull` pointer.
    ///
    /// # Safety
    /// The requirements are the same as for [`Vec64::from_raw_parts`].
    #[inline]
    pub unsafe fn from_parts(ptr: NonNull<T>, length: usize, capacity: usize) -> Self {
        // SAFETY: upheld by the caller.
        unsafe { Self::from_raw_parts(ptr.as_ptr(), length, capacity) }
    }

    /// Decomposes the vector into its pointer, length and capacity.
    ///
    /// The caller becomes responsible for the allocation. Consider
    /// [`Vec64::from_raw_parts`] for returning it to a `Vec64`.
    #[must_use = "losing the pointer will leak memory"]
    #[inline]
    pub fn into_raw_parts(self) -> (*mut T, usize, usize) {
        let this = ManuallyDrop::new(self);
        (this.ptr.as_ptr(), this.len, this.cap)
    }

    /// Decomposes the vector into its pointer, length and capacity, with the
    /// pointer as `NonNull`.
    #[must_use = "losing the pointer will leak memory"]
    #[inline]
    pub fn into_parts(self) -> (NonNull<T>, usize, usize) {
        let this = ManuallyDrop::new(self);
        (this.ptr, this.len, this.cap)
    }

    /// Returns the number of elements.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the vector contains no elements.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the number of elements the vector can store without reallocating.
    ///
    /// This is `usize::MAX` for zero-sized elements.
    #[inline]
    pub const fn capacity(&self) -> usize {
        self.cap
    }

    /// Returns a reference to the underlying allocator.
    #[inline]
    pub const fn allocator(&self) -> &Vec64Alloc {
        &Vec64Alloc {}
    }

    /// Returns a pointer to the first element, or a dangling pointer when
    /// nothing is allocated.
    ///
    /// The pointer is valid for the full capacity.
    #[inline]
    pub const fn as_ptr(&self) -> *const T {
        self.ptr.as_ptr()
    }

    /// Returns a mutable pointer to the first element, or a dangling pointer
    /// when nothing is allocated.
    ///
    /// The pointer is valid for the full capacity.
    #[inline]
    pub const fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr.as_ptr()
    }

    /// Returns the elements as a slice.
    #[inline]
    pub const fn as_slice(&self) -> &[T] {
        // SAFETY: the first `len` elements are initialised, and the pointer is
        // aligned and non-null when nothing is allocated.
        unsafe { slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    /// Returns the elements as a mutable slice.
    #[inline]
    pub const fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: as for `as_slice`, with exclusive access through `&mut self`.
        unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    /// Returns the unused capacity as a slice of `MaybeUninit<T>`.
    ///
    /// After initialising elements in the slice, call [`Vec64::set_len`] to
    /// include them in the vector.
    #[inline]
    pub fn spare_capacity_mut(&mut self) -> &mut [MaybeUninit<T>] {
        // SAFETY: the slots between the length and the capacity are allocated,
        // and `MaybeUninit` is valid without initialisation.
        unsafe {
            slice::from_raw_parts_mut(
                self.ptr.as_ptr().add(self.len).cast::<MaybeUninit<T>>(),
                self.cap - self.len,
            )
        }
    }

    /// Sets the length without changing any elements.
    ///
    /// # Safety
    /// - `new_len` must be less than or equal to the capacity.
    /// - The elements in `[old_len, new_len)` must be initialised.
    #[inline]
    pub unsafe fn set_len(&mut self, new_len: usize) {
        debug_assert!(
            new_len <= self.cap,
            "Vec64::set_len: new length ({new_len}) > capacity ({})",
            self.cap
        );
        self.len = new_len;
    }

    /// Appends an element.
    ///
    /// # Panics
    /// Panics if the new capacity exceeds `isize::MAX` bytes.
    #[inline]
    pub fn push(&mut self, value: T) {
        // Use a local copy, as `grow_one` does not change the length.
        let len = self.len;
        if len == self.cap {
            // SAFETY: the condition above is the requirement of `grow_one`.
            unsafe { self.grow_one() };
        }
        // SAFETY: the capacity is greater than the length at this point.
        unsafe { self.ptr.as_ptr().add(len).write(value) };
        self.len = len + 1;
    }

    /// Appends an element and returns a mutable reference to it.
    #[inline]
    #[must_use = "if you don't need a reference to the value, use `Vec64::push` instead"]
    pub fn push_mut(&mut self, value: T) -> &mut T {
        self.push(value);
        // SAFETY: the last element was written above.
        unsafe { &mut *self.ptr.as_ptr().add(self.len - 1) }
    }

    /// Removes and returns the last element, or `None` if the vector is empty.
    #[inline]
    pub fn pop(&mut self) -> Option<T> {
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        // SAFETY: the element at the previous last index is initialised, and
        // is excluded from the vector by the shorter length.
        Some(unsafe { self.ptr.as_ptr().add(self.len).read() })
    }

    /// Removes and returns the last element if `predicate` returns `true` for it.
    pub fn pop_if(&mut self, predicate: impl FnOnce(&mut T) -> bool) -> Option<T> {
        let last = self.last_mut()?;
        if predicate(last) { self.pop() } else { None }
    }

    /// Reserves capacity for at least `additional` more elements.
    ///
    /// More space may be reserved, to reduce the number of later reallocations.
    #[inline]
    pub fn reserve(&mut self, additional: usize) {
        self.reserve_room(additional);
    }

    /// Reserves the minimum capacity for `additional` more elements.
    #[inline]
    pub fn reserve_exact(&mut self, additional: usize) {
        if additional > self.cap - self.len {
            self.as_custom_vec(|vec| vec.reserve_exact(additional));
        }
    }

    /// Reserves capacity as [`Vec64::reserve`] does, and returns an error if the
    /// capacity overflows or the allocation fails.
    #[inline]
    pub fn try_reserve(&mut self, additional: usize) -> Result<(), TryReserveError> {
        if additional <= self.cap - self.len {
            return Ok(());
        }
        self.as_custom_vec(|vec| vec.try_reserve(additional))
    }

    /// Reserves capacity as [`Vec64::reserve_exact`] does, and returns an error
    /// if the capacity overflows or the allocation fails.
    #[inline]
    pub fn try_reserve_exact(&mut self, additional: usize) -> Result<(), TryReserveError> {
        if additional <= self.cap - self.len {
            return Ok(());
        }
        self.as_custom_vec(|vec| vec.try_reserve_exact(additional))
    }

    /// Reduces the capacity to the length.
    #[inline]
    pub fn shrink_to_fit(&mut self) {
        if self.cap > self.len {
            self.as_custom_vec(|vec| vec.shrink_to_fit());
        }
    }

    /// Reduces the capacity to the larger of the length and `min_capacity`.
    #[inline]
    pub fn shrink_to(&mut self, min_capacity: usize) {
        if self.cap > min_capacity {
            self.as_custom_vec(|vec| vec.shrink_to(min_capacity));
        }
    }

    /// Converts into a boxed slice, discarding any unused capacity.
    pub fn into_boxed_slice(self) -> Box<[T], Vec64Alloc> {
        self.into_custom_vec().into_boxed_slice()
    }

    /// Leaks the vector and returns a mutable reference to its elements.
    #[inline]
    pub fn leak<'a>(self) -> &'a mut [T] {
        let this = ManuallyDrop::new(self);
        // SAFETY: the elements are initialised, and the allocation is never freed.
        unsafe { slice::from_raw_parts_mut(this.ptr.as_ptr(), this.len) }
    }

    /// Shortens the vector to `len` elements, dropping the rest.
    ///
    /// This has no effect when `len` is greater than or equal to the current
    /// length. The capacity is unchanged.
    #[inline]
    pub fn truncate(&mut self, len: usize) {
        if len > self.len {
            return;
        }
        let removed = self.len - len;
        // The shorter length excludes the elements if one panics while dropping.
        self.len = len;
        // SAFETY: the elements from `len` to the previous length are initialised,
        // and are excluded from the vector before they are dropped.
        unsafe {
            let first = self.ptr.as_ptr().add(len);
            ptr::drop_in_place(ptr::slice_from_raw_parts_mut(first, removed));
        }
    }

    /// Removes all elements. The capacity is unchanged.
    #[inline]
    pub fn clear(&mut self) {
        self.truncate(0);
    }

    /// Removes the element at `index` and returns it, replacing it with the
    /// last element.
    ///
    /// # Panics
    /// Panics if `index` is out of bounds.
    #[inline]
    #[track_caller]
    pub fn swap_remove(&mut self, index: usize) -> T {
        #[cold]
        #[inline(never)]
        #[track_caller]
        fn assert_failed(index: usize, len: usize) -> ! {
            panic!("swap_remove index (is {index}) should be < len (is {len})");
        }

        if index >= self.len {
            assert_failed(index, self.len);
        }
        self.as_custom_vec(|vec| vec.swap_remove(index))
    }

    /// Inserts an element at `index`, shifting later elements to the right.
    ///
    /// # Panics
    /// Panics if `index > len`.
    #[inline]
    #[track_caller]
    pub fn insert(&mut self, index: usize, element: T) {
        #[cold]
        #[inline(never)]
        #[track_caller]
        fn assert_failed(index: usize, len: usize) -> ! {
            panic!("insertion index (is {index}) should be <= len (is {len})");
        }

        if index > self.len {
            assert_failed(index, self.len);
        }
        self.reserve_room(1);
        self.as_custom_vec(|vec| vec.insert(index, element));
    }

    /// Inserts an element at `index` and returns a mutable reference to it.
    ///
    /// # Panics
    /// Panics if `index > len`.
    #[inline]
    #[track_caller]
    #[must_use = "if you don't need a reference to the value, use `Vec64::insert` instead"]
    pub fn insert_mut(&mut self, index: usize, element: T) -> &mut T {
        self.insert(index, element);
        // SAFETY: `insert` succeeded, therefore `index` is in bounds.
        unsafe { &mut *self.ptr.as_ptr().add(index) }
    }

    /// Removes and returns the element at `index`, shifting later elements to
    /// the left.
    ///
    /// # Panics
    /// Panics if `index` is out of bounds.
    #[track_caller]
    pub fn remove(&mut self, index: usize) -> T {
        #[cold]
        #[inline(never)]
        #[track_caller]
        fn assert_failed(index: usize, len: usize) -> ! {
            panic!("removal index (is {index}) should be < len (is {len})");
        }

        if index >= self.len {
            assert_failed(index, self.len);
        }
        self.as_custom_vec(|vec| vec.remove(index))
    }

    /// Retains the elements for which `f` returns `true`, in order.
    pub fn retain<F>(&mut self, f: F)
    where
        F: FnMut(&T) -> bool,
    {
        self.as_custom_vec(|vec| vec.retain(f));
    }

    /// Retains the elements for which `f` returns `true`, in order, with
    /// mutable access to each one.
    pub fn retain_mut<F>(&mut self, f: F)
    where
        F: FnMut(&mut T) -> bool,
    {
        self.as_custom_vec(|vec| vec.retain_mut(f));
    }

    /// Removes consecutive elements that resolve to the same key.
    #[inline]
    pub fn dedup_by_key<F, K>(&mut self, key: F)
    where
        F: FnMut(&mut T) -> K,
        K: PartialEq,
    {
        self.as_custom_vec(|vec| vec.dedup_by_key(key));
    }

    /// Removes consecutive elements for which `same_bucket` returns `true`.
    ///
    /// The elements are passed in opposite order from their order in the
    /// vector, and the first argument is the one that is removed.
    pub fn dedup_by<F>(&mut self, same_bucket: F)
    where
        F: FnMut(&mut T, &mut T) -> bool,
    {
        self.as_custom_vec(|vec| vec.dedup_by(same_bucket));
    }

    /// Moves all elements of `other` to the end of this vector, leaving `other`
    /// empty with its capacity unchanged.
    #[inline]
    pub fn append(&mut self, other: &mut Self) {
        self.reserve_room(other.len);
        self.as_custom_vec(|vec| other.as_custom_vec(|other| vec.append(other)));
    }

    /// Resizes to `new_len` elements, using `f` to create any new ones.
    #[inline]
    pub fn resize_with<F>(&mut self, new_len: usize, f: F)
    where
        F: FnMut() -> T,
    {
        if new_len > self.len {
            self.reserve_room(new_len - self.len);
            self.as_custom_vec(|vec| vec.resize_with(new_len, f));
        } else {
            self.truncate(new_len);
        }
    }

    /// Removes the elements in `range` and returns them as an iterator.
    ///
    /// Elements that have not been yielded are dropped with the iterator, and
    /// the tail then moves left to close the gap. The capacity is unchanged.
    ///
    /// ## Leaking
    /// If the iterator is leaked, for example through [`mem::forget`], the
    /// vector is left with the elements before the range. The remaining
    /// elements are leaked.
    ///
    /// # Panics
    /// Panics if the start is greater than the end, or the end is greater than
    /// the length.
    ///
    /// # Examples
    /// ```
    /// use vec64::{Vec64, vec64};
    ///
    /// let mut v = vec64![1, 2, 3, 4];
    /// let removed: Vec64<i32> = v.drain(1..3).collect();
    /// assert_eq!(&v[..], &[1, 4]);
    /// assert_eq!(&removed[..], &[2, 3]);
    /// ```
    #[track_caller]
    pub fn drain<R>(&mut self, range: R) -> Drain<'_, T>
    where
        R: RangeBounds<usize>,
    {
        let range = resolve_range(range, self.len);
        drain_range(self, range)
    }

    /// Replaces the elements in `range` with those from `replace_with`, and
    /// returns the removed elements as an iterator.
    ///
    /// The replacement takes place when the iterator is dropped. The two sides
    /// can have different lengths.
    ///
    /// # Panics
    /// Panics if the start is greater than the end, or the end is greater than
    /// the length.
    ///
    /// # Examples
    /// ```
    /// use vec64::{Vec64, vec64};
    ///
    /// let mut v = vec64![1, 2, 3, 4];
    /// let removed: Vec64<i32> = v.splice(1..3, [7, 8, 9]).collect();
    /// assert_eq!(&v[..], &[1, 7, 8, 9, 4]);
    /// assert_eq!(&removed[..], &[2, 3]);
    /// ```
    #[inline]
    #[track_caller]
    pub fn splice<R, I>(&mut self, range: R, replace_with: I) -> Splice<'_, I::IntoIter>
    where
        R: RangeBounds<usize>,
        I: IntoIterator<Item = T>,
    {
        let range = resolve_range(range, self.len);
        Splice::new(RemovedRange::new(self, range), replace_with.into_iter())
    }

    /// Returns an iterator that removes and yields the elements in `range` for
    /// which `filter` returns `true`.
    ///
    /// Elements that have not been visited when the iterator is dropped are
    /// retained.
    ///
    /// # Panics
    /// Panics if the start is greater than the end, or the end is greater than
    /// the length.
    ///
    /// # Examples
    /// ```
    /// use vec64::{Vec64, vec64};
    ///
    /// let mut v = vec64![1, 2, 3, 4, 5];
    /// let even: Vec64<i32> = v.extract_if(.., |x| *x % 2 == 0).collect();
    /// assert_eq!(&v[..], &[1, 3, 5]);
    /// assert_eq!(&even[..], &[2, 4]);
    /// ```
    #[track_caller]
    pub fn extract_if<F, R>(&mut self, range: R, filter: F) -> ExtractIf<'_, T, F>
    where
        F: FnMut(&mut T) -> bool,
        R: RangeBounds<usize>,
    {
        let range = resolve_range(range, self.len);
        ExtractIf::new(self, range, filter)
    }

    /// Drops the elements in `[start, end)` in order, and shifts the tail left
    /// with an in-place copy.
    ///
    /// If an element panics while dropping, the remaining elements in the range
    /// are still dropped and the tail is retained, matching `Vec::drain`.
    ///
    /// # Safety
    /// Caller must guarantee `start <= end <= self.len()`.
    pub(super) unsafe fn drop_and_shift(&mut self, start: usize, end: usize) {
        /// Shifts the tail and restores the length, including while unwinding.
        struct TailGuard<'a, T> {
            vec: &'a mut Vec64<T>,
            start: usize,
            end: usize,
            len: usize,
        }

        impl<T> Drop for TailGuard<'_, T> {
            fn drop(&mut self) {
                let tail = self.len - self.end;
                // SAFETY: `[end, len)` holds initialised elements inside the
                // allocation, and everything in `[start, end)` is dropped.
                unsafe {
                    let base = self.vec.as_mut_ptr();
                    ptr::copy(base.add(self.end), base.add(self.start), tail);
                    self.vec.set_len(self.start + tail);
                }
            }
        }

        let len = self.len;
        // SAFETY: `start <= len`. The shorter length excludes the range and the
        // tail from the vector until the guard restores it.
        unsafe { self.set_len(start) };
        let guard = TailGuard { vec: self, start, end, len };
        // SAFETY: elements in `[start, end)` are initialised and excluded from
        // the vector, and are dropped once here.
        unsafe {
            let first = guard.vec.as_mut_ptr().add(start);
            ptr::drop_in_place(ptr::slice_from_raw_parts_mut(first, end - start));
        }
    }
}

impl<T: Clone> Vec64<T> {
    /// Resizes to `new_len` elements, using clones of `value` for any new ones.
    #[inline]
    pub fn resize(&mut self, new_len: usize, value: T) {
        if new_len > self.len {
            self.reserve_room(new_len - self.len);
            self.as_custom_vec(|vec| vec.resize(new_len, value));
        } else {
            self.truncate(new_len);
        }
    }

    /// Clones all elements in `other` to the end of the vector.
    #[inline]
    pub fn extend_from_slice(&mut self, other: &[T]) {
        self.reserve_room(other.len());
        self.as_custom_vec(|vec| vec.extend_from_slice(other));
    }

    /// Clones the elements in the range `src` to the end of the vector.
    ///
    /// # Panics
    /// Panics if the start is greater than the end, or the end is greater than
    /// the length.
    #[inline]
    #[track_caller]
    pub fn extend_from_within<R>(&mut self, src: R)
    where
        R: RangeBounds<usize>,
    {
        let range = resolve_range(src, self.len);
        self.reserve_room(range.len());
        self.as_custom_vec(|vec| vec.extend_from_within(range));
    }
}

impl<T: PartialEq> Vec64<T> {
    /// Removes consecutive repeated elements.
    #[inline]
    pub fn dedup(&mut self) {
        self.as_custom_vec(|vec| vec.dedup());
    }
}

impl<T, const N: usize> Vec64<[T; N]> {
    /// Flattens a vector of arrays into a vector of their elements, reusing the
    /// allocation.
    ///
    /// # Panics
    /// Panics if the resulting length overflows a `usize`, which is only
    /// possible for zero-sized elements.
    pub fn into_flattened(self) -> Vec64<T> {
        Vec64::from(self.into_custom_vec().into_flattened())
    }
}

// Compile-time checks for the layout that C and other compilers rely on.
const _: () = {
    assert!(mem::size_of::<Vec64<u8>>() == 3 * mem::size_of::<usize>());
    assert!(mem::align_of::<Vec64<u8>>() == mem::align_of::<usize>());
    assert!(mem::offset_of!(Vec64<u8>, ptr) == 0);
    assert!(mem::offset_of!(Vec64<u8>, len) == mem::size_of::<usize>());
    assert!(mem::offset_of!(Vec64<u8>, cap) == 2 * mem::size_of::<usize>());

    assert!(mem::size_of::<Vec64<String>>() == mem::size_of::<Vec64<u8>>());
    assert!(mem::offset_of!(Vec64<String>, ptr) == 0);
    assert!(mem::offset_of!(Vec64<String>, len) == mem::size_of::<usize>());
    assert!(mem::offset_of!(Vec64<String>, cap) == 2 * mem::size_of::<usize>());

    assert!(mem::size_of::<Option<Vec64<u8>>>() == mem::size_of::<Vec64<u8>>());
};
