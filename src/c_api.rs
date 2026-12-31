//! C functions for [`Vec64`], declared for C in `include/vec64.h`.
//!
//! ## Context
//! C, Python and Go can read a `Vec64` in place through its fixed layout. Changes to its
//! size must use the allocator that owns the memory, which these functions provide.
//!
//! ## Details
//! - Elements are identified by their size in bytes, which allows the same functions to
//!   support every type without drop logic, such as `double`.
//! - Vectors are interchangeable with those created in Rust, provided that both sides use
//!   the same global allocator and the same features of this crate.
//! - Functions that can fail return `false` and leave the vector unchanged. This covers
//!   sizes that overflow, failed allocations and positions that are out of range.
//! - Methods with closures or iterators, such as `retain` and `drain`, are not included.
//!
//! ## Safety
//! Callers must provide:
//! - pointers to valid vectors, with the size of their elements as `element_size`.
//! - elements that do not own other memory, and that do not require an alignment above 64
//!   bytes.
//! - pointers to elements that are valid for the number of elements read or written. Values
//!   to add can come from the same vector, and removed values cannot be written to it.

use std::mem::{ManuallyDrop, MaybeUninit};
use std::ptr;
use std::slice;

use crate::Vec64;
use crate::alloc64::ALIGN_64;

/// Returns an empty vector, which does not allocate.
#[unsafe(no_mangle)]
pub extern "C" fn vec64_new() -> Vec64<u8> {
    // SAFETY: no memory is accessed or freed through a vector without capacity. The
    // address is aligned for every supported element type.
    unsafe { Vec64::from_raw_parts(ptr::without_provenance_mut(ALIGN_64), 0, 0) }
}

/// Changes the allocation to fit `capacity` elements, which must not be less than the
/// length. Returns `false` if the size overflows or the allocation fails.
///
/// # Safety
/// See the module documentation.
unsafe fn set_capacity(vec: *mut Vec64<u8>, capacity: usize, element_size: usize) -> bool {
    let Some(size) = capacity.checked_mul(element_size).filter(|size| *size > 0) else {
        return false;
    };
    // SAFETY: the caller guarantees that `vec` is valid. The original is only replaced
    // once the new allocation has succeeded.
    let (ptr, len, cap) = unsafe { vec.read() }.into_raw_parts();
    // SAFETY: allocations from `Vec64Alloc` depend on their size, and on alignment only
    // above 64 bytes. The same memory is therefore valid as a vector of bytes.
    let mut bytes = ManuallyDrop::new(unsafe {
        Vec64::<u8>::from_raw_parts(ptr, len * element_size, cap * element_size)
    });
    if capacity > cap {
        if bytes.try_reserve_exact(size - len * element_size).is_err() {
            return false;
        }
    } else {
        bytes.shrink_to(size);
    }
    debug_assert_eq!(bytes.capacity(), size);
    // SAFETY: the allocation fits `capacity` elements, and the first `len` are retained.
    unsafe { vec.write(Vec64::from_raw_parts(bytes.as_mut_ptr(), len, capacity)) };
    true
}

/// Returns a pointer to the element at `index`.
///
/// # Safety
/// `index` must not exceed the capacity.
unsafe fn element(vec: *mut Vec64<u8>, index: usize, element_size: usize) -> *mut u8 {
    // SAFETY: upheld by the caller.
    unsafe { (*vec).as_mut_ptr().add(index * element_size) }
}

/// Reserves space for `additional` elements that are read from `source`.
///
/// Returns the address to read from, which changes when `source` refers to elements of
/// `vec` and the vector reallocates. Returns `None` if the space is not available.
///
/// # Safety
/// See the module documentation.
unsafe fn reserve_for(
    vec: *mut Vec64<u8>,
    additional: usize,
    source: *const u8,
    element_size: usize,
) -> Option<*const u8> {
    // SAFETY: upheld by the caller. The offset is only used within the allocation, which
    // retains its contents when it grows.
    unsafe {
        let offset = source.addr().wrapping_sub((*vec).as_ptr().addr());
        let within = offset < (*vec).len() * element_size;
        let reserved = vec64_reserve(vec, additional, element_size);
        reserved.then(|| if within { (*vec).as_ptr().add(offset) } else { source })
    }
}

/// Reserves space for at least `additional` more elements, with amortised growth.
///
/// # Safety
/// See the [module documentation](self).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vec64_reserve(
    vec: *mut Vec64<u8>,
    additional: usize,
    element_size: usize,
) -> bool {
    // SAFETY: upheld by the caller.
    unsafe {
        let (len, cap) = ((*vec).len(), (*vec).capacity());
        match len.checked_add(additional) {
            None => false,
            Some(_) if element_size == 0 => false,
            Some(required) if required <= cap => true,
            Some(required) => {
                set_capacity(vec, required.max(cap.saturating_mul(2)).max(4), element_size)
            }
        }
    }
}

/// Reduces the capacity to the length.
///
/// # Safety
/// See the [module documentation](self).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vec64_shrink_to_fit(vec: *mut Vec64<u8>, element_size: usize) {
    // SAFETY: upheld by the caller.
    unsafe {
        let (len, cap) = ((*vec).len(), (*vec).capacity());
        if len == 0 {
            vec64_free(vec, element_size);
        } else if len < cap {
            set_capacity(vec, len, element_size);
        }
    }
}

/// Frees the memory and leaves an empty vector.
///
/// # Safety
/// See the [module documentation](self).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vec64_free(vec: *mut Vec64<u8>, element_size: usize) {
    // SAFETY: upheld by the caller. Replace the vector before freeing its memory, which
    // is valid as a vector of bytes as described in `set_capacity`.
    unsafe {
        let (ptr, _, cap) = vec.replace(vec64_new()).into_raw_parts();
        if cap > 0 && element_size > 0 {
            drop(Vec64::<u8>::from_raw_parts(ptr, 0, cap * element_size));
        }
    }
}

/// Appends `count` elements.
///
/// # Safety
/// See the [module documentation](self).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vec64_extend(
    vec: *mut Vec64<u8>,
    elements: *const u8,
    count: usize,
    element_size: usize,
) -> bool {
    // SAFETY: upheld by the caller, and the space is reserved first.
    unsafe {
        let Some(elements) = reserve_for(vec, count, elements, element_size) else {
            return false;
        };
        let len = (*vec).len();
        if count > 0 {
            let target = element(vec, len, element_size);
            target.copy_from_nonoverlapping(elements, count * element_size);
        }
        (*vec).set_len(len + count);
    }
    true
}

/// Appends an element.
///
/// # Safety
/// See the [module documentation](self).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vec64_push(
    vec: *mut Vec64<u8>,
    value: *const u8,
    element_size: usize,
) -> bool {
    // SAFETY: upheld by the caller.
    unsafe { vec64_extend(vec, value, 1, element_size) }
}

/// Removes the last element and writes it to `value`. Returns `false` if the vector is
/// empty.
///
/// # Safety
/// See the [module documentation](self).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vec64_pop(
    vec: *mut Vec64<u8>,
    value: *mut u8,
    element_size: usize,
) -> bool {
    // SAFETY: upheld by the caller, and `vec64_remove` checks the position.
    unsafe { vec64_remove(vec, (*vec).len().wrapping_sub(1), value, element_size) }
}

/// Inserts an element at `index`, shifting later elements to the right.
///
/// # Safety
/// See the [module documentation](self).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vec64_insert(
    vec: *mut Vec64<u8>,
    index: usize,
    value: *const u8,
    element_size: usize,
) -> bool {
    // SAFETY: upheld by the caller. The position is checked, and the rotated bytes are
    // the elements from `index` onwards.
    unsafe {
        let len = (*vec).len();
        if index > len || !vec64_push(vec, value, element_size) {
            return false;
        }
        let moved = element(vec, index, element_size);
        let size = (len + 1 - index) * element_size;
        slice::from_raw_parts_mut(moved.cast::<MaybeUninit<u8>>(), size).rotate_right(element_size);
    }
    true
}

/// Removes the element at `index`, shifting later elements to the left. The element is
/// written to `value`, unless `value` is null.
///
/// # Safety
/// See the [module documentation](self).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vec64_remove(
    vec: *mut Vec64<u8>,
    index: usize,
    value: *mut u8,
    element_size: usize,
) -> bool {
    // SAFETY: upheld by the caller, and the position is checked.
    unsafe {
        if index >= (*vec).len() {
            return false;
        }
        if !value.is_null() {
            value.copy_from_nonoverlapping(element(vec, index, element_size), element_size);
        }
        vec64_delete_range(vec, index, index + 1, element_size)
    }
}

/// Removes the elements in `[start, end)`, shifting later elements to the left.
///
/// # Safety
/// See the [module documentation](self).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vec64_delete_range(
    vec: *mut Vec64<u8>,
    start: usize,
    end: usize,
    element_size: usize,
) -> bool {
    // SAFETY: upheld by the caller, and the range is checked.
    unsafe {
        let len = (*vec).len();
        if start > end || end > len {
            return false;
        }
        let tail = element(vec, end, element_size);
        tail.copy_to(element(vec, start, element_size), (len - end) * element_size);
        (*vec).set_len(len - (end - start));
    }
    true
}

/// Shortens the vector to `len` elements. Longer lengths have no effect.
///
/// # Safety
/// See the [module documentation](self).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vec64_truncate(vec: *mut Vec64<u8>, len: usize) {
    // SAFETY: upheld by the caller, and the length does not increase.
    unsafe { (*vec).set_len(len.min((*vec).len())) }
}

/// Resizes to `len` elements, using copies of `value` for any new ones.
///
/// # Safety
/// See the [module documentation](self).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vec64_resize(
    vec: *mut Vec64<u8>,
    len: usize,
    value: *const u8,
    element_size: usize,
) -> bool {
    // SAFETY: upheld by the caller, and the space is reserved first.
    unsafe {
        let old_len = (*vec).len();
        if len > old_len {
            let Some(value) = reserve_for(vec, len - old_len, value, element_size) else {
                return false;
            };
            for index in old_len..len {
                element(vec, index, element_size).copy_from_nonoverlapping(value, element_size);
            }
        }
        (*vec).set_len(len);
    }
    true
}

/// Moves all elements of `other` to the end of `vec`, leaving `other` empty with its
/// capacity unchanged. Returns `false` if both are the same vector.
///
/// # Safety
/// See the [module documentation](self).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vec64_append(
    vec: *mut Vec64<u8>,
    other: *mut Vec64<u8>,
    element_size: usize,
) -> bool {
    // SAFETY: upheld by the caller, and the vectors are separate.
    unsafe {
        if ptr::eq(vec, other) {
            return false;
        }
        let appended = vec64_extend(vec, (*other).as_ptr(), (*other).len(), element_size);
        if appended {
            (*other).set_len(0);
        }
        appended
    }
}

/// Copies the elements of `vec` to a new vector in `copy`.
///
/// # Safety
/// See the [module documentation](self). The previous contents of `copy` are overwritten
/// without being freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vec64_clone(
    copy: *mut Vec64<u8>,
    vec: *const Vec64<u8>,
    element_size: usize,
) -> bool {
    // SAFETY: upheld by the caller.
    unsafe {
        let mut new = ManuallyDrop::new(vec64_new());
        let target = &raw mut *new;
        let len = (*vec).len();
        if len > 0
            && !(set_capacity(target, len, element_size)
                && vec64_extend(target, (*vec).as_ptr(), len, element_size))
        {
            return false;
        }
        copy.write(ManuallyDrop::into_inner(new));
    }
    true
}

/// Moves the elements from `at` onwards to a new vector in `tail`.
///
/// # Safety
/// See the [module documentation](self). The previous contents of `tail` are overwritten
/// without being freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vec64_split_off(
    vec: *mut Vec64<u8>,
    at: usize,
    tail: *mut Vec64<u8>,
    element_size: usize,
) -> bool {
    // SAFETY: upheld by the caller, and the position is checked.
    unsafe {
        let len = (*vec).len();
        if at > len {
            return false;
        }
        let mut new = ManuallyDrop::new(vec64_new());
        let target = &raw mut *new;
        let count = len - at;
        if count > 0
            && !(set_capacity(target, count, element_size)
                && vec64_extend(target, element(vec, at, element_size), count, element_size))
        {
            return false;
        }
        (*vec).set_len(at);
        tail.write(ManuallyDrop::into_inner(new));
    }
    true
}
