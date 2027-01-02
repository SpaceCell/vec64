# Changelog

## [0.6.2] - 2027-01-02

### Added
- `AppendOnlyVec::new_at` constructs a vector where `push` starts at a given index. The slots below it can be written separately through `AppendOnlyVec::slots_ptr`, for example while other threads push.

## [0.6.1] - 2027-01-01

### Changed
- Reworked the underlying storage of `AppendOnlyVec` around `Vec64`, establishing a fixed C ABI-compatible memory layout.
- Improved concurrent append performance in `AppendOnlyVec::push` through batched publication of pending values, reducing coordination overhead under contention.

### Fixed
- Resolved a concurrency issue in `AppendOnlyVec::push` that could cause execution to stall when the number of threads exceeded the available CPU cores.

## [0.6.0] Stable Rust and C layout - 2026-12-31

`Vec64` now has a fixed layout, and `vec64` builds on stable Rust from version 1.100. The fixed layout means that a `Vec64` can be shared with C, and between Rust programs built with different compiler versions.

### Added
- `Vec64` has a fixed C layout of pointer, length and capacity. C programs, and Rust code built with a different compiler version, can read it in place.
- `Vec64` provides the stable methods of `Vec`, including `from_fn`, `from_parts`, `into_parts` and `into_raw_parts`.
- `drain`, `splice` and `extract_if` return the new public types `Drain`, `Splice` and `ExtractIf`, which work on both stable and nightly Rust.
- `IntoIter<T>` - public alias for the iterator returned by `Vec64::into_iter`.
- `Vec64` can now be created from arrays, `Cow<[T]>` and `Box<[T]>` using `From`.
- `Vec64` can also now be compared with slices, arrays and `Cow<[T]>`, and implements `Eq`, `Ord` and `Hash`.
- `extend` accepts references to `Copy` types, for example `v.extend(&[1, 2])`.
- `Vec64::new` can be called in constants.
- `Vec64::zeros` creates a vector of zeros for the primitive number types. The `ZeroBits` trait marks the types that support it, and can be implemented for other types where all-zero bits are a valid value.
- `CVec` - Has the same fixed C layout as `Vec64`, but uses the program's global allocator without requiring 64-byte alignment. It is for small collections where `Vec` would normally be used but a stable layout guarantee across compiler versions is required. At the time of writing this last changed in regular `Vec` in Rust 1.76 in February 2024. `CVec` is ergonomically compatible with `Vec` and returns it where possible (at zero-cost).

### Changed
- Converting a `Vec` reuses its memory when the elements are aligned to at least 64 bytes. With the `mmap` feature, sizes that use a memory mapping are still copied.

### Fixed
- `vec64![a, b]` and `vec64![bool a, b]` evaluate each element once. Previously, each element was evaluated twice.
- `try_reserve` and `try_reserve_exact` return an error for sizes within 64 bytes of the maximum. `Alloc64Global` returns a null pointer for these sizes.

### Breaking changes
There are some minor costs and intentionally minimised compromises as a result of the benefits of stabilisation and C-ABI compatibility:

- The inner `Vec` is no longer available through `.0`. Use `Vec64::from(vec)` and `Vec::from(vec64)` to convert. Conversions to and from `Vec<T, Vec64Alloc>` do not copy.
- `Vec64<T>` dereferences to `[T]` rather than `Vec<T, Vec64Alloc>`.
- In a `Vec64` of references, the referenced values must be declared before the vector.
- Enums that contain a `Vec64` may be larger than before. `Option<Vec64<T>>` is still the same size as `Vec64<T>`.
- The minimum supported Rust version is 1.100.

## [0.5.4] - 2026-10-04

Nightly compatibility release.

`Alloc64` and `MAllocPg64` implement the `AllocatorNightly` marker trait,
which `Vec::drain` and related methods require from Rust nightly 2026-10-03.
There is no public API change.

## [0.5.3] - 2026-10-01

Nightly compatibility release.

The 2026-09-30 Rust nightly stabilises the core of `allocator_api` and moves
the remaining unstable allocator surface, including `Vec::drain` on custom
allocators, to the new `allocator_ext` feature. The crate now enables
`allocator_ext` in place of `allocator_api` and requires the 2026-09-30
nightly or later. There is no public API change.

## [0.5.2] - 2026-09-16

Added `Vec64::zeroed`, an unsafe constructor that allocates zero-initialised
elements through the allocator's zeroed path, avoiding a separate fill pass.

## [0.5.1] - 2026-08-28

Nightly compatibility release.

The unstable `allocator_api` raw-parts methods were renamed for consistency
with `Box::into_raw_with_allocator`, so `Vec::into_raw_parts_with_alloc` is
now `Vec::into_raw_parts_with_allocator`. This only affects the `mmap`
feature's internal `try_mremap_append` path, so there is no public API
change and this is a patch version bump.

## [0.5.0] - 2026-08-15

Nightly compatibility release.

As of the 2026-08-14 Rust nightly the unstable `allocator_api` `Allocator`
trait no longer provides a `by_ref` method, so the `by_ref` overrides on
`Alloc64` and `MAllocPg64` stopped compiling. Both overrides are removed.
Where code previously called `alloc.by_ref()`, take a reference to the
allocator with `&alloc`, which acts as an allocator through the standard
`impl Allocator for &A` blanket. Removing the methods is a breaking change,
so this is a minor version bump.
