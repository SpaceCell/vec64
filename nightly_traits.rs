//! Implements nightly-only traits. `build.rs` compiles this file to check whether the
//! compiler provides them.

#![crate_type = "lib"]
#![cfg_attr(trusted_len, feature(trusted_len))]
#![cfg_attr(allocator_nightly, feature(allocator_ext))]

#[cfg(allocator_nightly)]
use std::alloc::{AllocError, Allocator, AllocatorNightly, Layout};
#[cfg(trusted_len)]
use std::iter::TrustedLen;
#[cfg(allocator_nightly)]
use std::ptr::NonNull;

#[cfg(trusted_len)]
pub struct Elements<I>(I);

#[cfg(trusted_len)]
impl<I: Iterator> Iterator for Elements<I> {
    type Item = I::Item;

    fn next(&mut self) -> Option<I::Item> {
        self.0.next()
    }
}

#[cfg(trusted_len)]
unsafe impl<I: Iterator> TrustedLen for Elements<I> {}

#[cfg(allocator_nightly)]
pub struct NoMemory;

#[cfg(allocator_nightly)]
unsafe impl Allocator for NoMemory {
    fn allocate(&self, _layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        Err(AllocError)
    }

    unsafe fn deallocate(&self, _ptr: NonNull<u8>, _layout: Layout) {}
}

#[cfg(allocator_nightly)]
impl AllocatorNightly for NoMemory {}
