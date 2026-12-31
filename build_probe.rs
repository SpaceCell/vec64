//! Compiled by `build.rs` to check whether the compiler provides an unstable trait.

#![crate_type = "lib"]
#![cfg_attr(trusted_len, feature(trusted_len))]
#![cfg_attr(allocator_nightly, feature(allocator_ext))]

#[cfg(trusted_len)]
pub struct Probe<I>(I);

#[cfg(trusted_len)]
impl<I: Iterator> Iterator for Probe<I> {
    type Item = I::Item;

    fn next(&mut self) -> Option<I::Item> {
        self.0.next()
    }
}

#[cfg(trusted_len)]
unsafe impl<I: Iterator> std::iter::TrustedLen for Probe<I> {}

#[cfg(allocator_nightly)]
pub struct Probe;

#[cfg(allocator_nightly)]
unsafe impl std::alloc::Allocator for Probe {
    fn allocate(
        &self,
        _layout: std::alloc::Layout,
    ) -> Result<std::ptr::NonNull<[u8]>, std::alloc::AllocError> {
        Err(std::alloc::AllocError)
    }

    unsafe fn deallocate(&self, _ptr: std::ptr::NonNull<u8>, _layout: std::alloc::Layout) {}
}

#[cfg(allocator_nightly)]
impl std::alloc::AllocatorNightly for Probe {}
