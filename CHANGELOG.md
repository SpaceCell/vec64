# Changelog

## Unreleased

`Vec64` now has a fixed layout, and `vec64` builds on stable Rust from version
1.100.

### Added
- `Vec64` is a `#[repr(C)]` struct of pointer, length and capacity, which other
  compilers and C can read in place.
- The stable methods of `Vec` are now defined on `Vec64`, including
  `from_fn`, `from_parts`, `into_parts` and `into_raw_parts`.
- `Drain`, `Splice` and `ExtractIf` are the iterators returned by
  `Vec64::drain`, `Vec64::splice` and `Vec64::extract_if`. `Drain` is an alias
  for `std::vec::IntoIter<T, TailGuard<'_, T>>`, and `TailGuard` restores the
  source vector when the iterator is dropped.
- `IntoIter<T>` is an alias for the iterator returned by `Vec64::into_iter`.
- `Vec64` implements `From` for `[T; N]`, `&[T; N]`, `&mut [T; N]`, `Cow<[T]>` and
  `Box<[T]>`.
- `Vec64` compares with slices, arrays and `Cow<[T]>`, and implements `Eq`, `Ord`
  and `Hash`. `extend` also accepts iterators over references to `Copy` types.
- `Vec64::new` can now be called in constants.
- ZeroBits trait for faster zero initiation when simply making all the bits zero works. For certain types, this is an invalid operation, hence the marker trait helps avoid
  unsafe propagating for every call-site once implemented for a given type.

### Changed
- Converting a `Vec` with elements aligned to at least 64 bytes now reuses its
  memory. Under the `mmap` feature, sizes that use a memory mapping are still
  copied.

### Fixed
- `vec64![a, b]` and `vec64![bool a, b]` evaluated each element twice, which ran
  function calls and allocations an additional time.
- `try_reserve` and `try_reserve_exact` now return an error for sizes within 64
  bytes of the maximum, where they previously panicked. `Alloc64Global` returns
  a null pointer for these sizes.

### Breaking changes
- The inner `Vec` is no longer available through `.0`, and `Vec64(vec)` is
  replaced by `Vec64::from(vec)`. `Vec::from(vec64)` converts in the other
  direction without copying.
- `Vec64<T>` now dereferences to `[T]` rather than `Vec<T, Vec64Alloc>`.
- Values borrowed by the elements of a `Vec64` must now outlive the `Vec64`
  itself. For example, in `Vec64<&T>`, the referenced values need to be declared
  before the vector.
- `Option<Vec64<T>>` has the same size as `Vec64<T>`, whereas other enums that
  contain a `Vec64` may be larger than before.
- The minimum supported Rust version is now 1.100.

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
