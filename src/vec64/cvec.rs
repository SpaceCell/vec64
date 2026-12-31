//! # **CVec** - *Vector with a Fixed Layout in Ordinary Memory*
//!
//! Provides the same API as `Vec`, with a field order that does not depend on the
//! compiler version. `CVec` suits small lists that are shared with C, or between Rust
//! programs built with different compilers. For data buffers, consider
//! [`Vec64`](crate::Vec64), which has the same layout and is aligned for SIMD.
//!
//! ## Example
//! ```
//! use vec64::CVec;
//!
//! let mut list = CVec::from(vec!["id", "price"]);
//! list.push("volume");
//! assert_eq!(list, vec!["id", "price", "volume"]);
//!
//! // Cloning returns a standard `Vec`
//! let copy: Vec<&str> = list.clone();
//!
//! // Converts back to a `Vec` without copying the elements
//! let original: Vec<&str> = list.into();
//! assert_eq!(original, copy);
//! ```

use std::alloc::Global;
use std::marker::PhantomData;
use std::ptr::NonNull;

/// Vector with a fixed C layout, allocated by `A`.
///
/// [`CVec`](crate::CVec) and [`Vec64`](crate::Vec64) are this type with the global
/// allocator and the 64-byte aligned allocator. The allocator does not take up any space.
#[repr(C)]
pub struct CVec<T, A: CVecAlloc> {
    pub(super) ptr: NonNull<T>,
    pub(super) len: usize,
    pub(super) cap: usize,
    pub(super) alloc: PhantomData<A>,
}

mod sealed {
    use std::alloc::{Allocator, Global};

    use crate::Vec64Alloc;

    /// Allocators that [`CVec`](super::CVec) supports.
    ///
    /// Every value of the allocator must be able to free memory from any other, as the
    /// vector does not store one. The trait is private to the crate for this reason.
    pub trait CVecAlloc: Allocator + Clone + Default + 'static {}

    impl CVecAlloc for Global {}
    impl CVecAlloc for Vec64Alloc {}
}

pub(super) use sealed::CVecAlloc;

// SAFETY: `CVec` owns its elements, and can be sent whenever `T` can.
unsafe impl<T: Send, A: CVecAlloc> Send for CVec<T, A> {}
// SAFETY: `&CVec` only provides shared access to the elements.
unsafe impl<T: Sync, A: CVecAlloc> Sync for CVec<T, A> {}

impl<T, A: CVecAlloc> Drop for CVec<T, A> {
    #[inline]
    fn drop(&mut self) {
        // SAFETY: the fields describe an allocation from `A` that this value owns.
        // `Vec` drops the elements and frees the memory.
        drop(unsafe {
            Vec::from_raw_parts_in(self.ptr.as_ptr(), self.len, self.cap, A::default())
        });
    }
}

impl<T: Clone> CVec<T, Global> {
    /// Returns a copy of the elements as a `Vec`.
    #[inline]
    pub fn clone(&self) -> Vec<T> {
        self.to_vec()
    }
}

impl<T> CVec<T, Global> {
    /// Creates a vector from the pointer, length and capacity of an allocation.
    ///
    /// # Safety
    /// The requirements are the same as for [`Vec::from_raw_parts`].
    #[inline]
    pub unsafe fn from_raw_parts(ptr: *mut T, length: usize, capacity: usize) -> Self {
        // SAFETY: upheld by the caller.
        Self::from(unsafe { Vec::from_raw_parts(ptr, length, capacity) })
    }

    /// Creates a vector as [`CVec::from_raw_parts`] does, using a `NonNull` pointer.
    ///
    /// # Safety
    /// The requirements are the same as for [`Vec::from_raw_parts`].
    #[inline]
    pub unsafe fn from_parts(ptr: NonNull<T>, length: usize, capacity: usize) -> Self {
        // SAFETY: upheld by the caller.
        unsafe { Self::from_raw_parts(ptr.as_ptr(), length, capacity) }
    }

    /// Returns a reference to the underlying allocator.
    #[inline]
    pub const fn allocator(&self) -> &Global {
        &Global
    }
}
