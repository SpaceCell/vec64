# Vec64

Rust vector with a 64-byte-aligned allocator for SIMD and high-performance data processing.

## Overview

`Vec64<T>` is a familiar drop-in `Vec` replacement that guarantees that the allocation begins on a 64-byte boundary. It supports cache-line alignment and wide SIMD operations, including AVX-512. It is practically as fast as `Vec`, and also includes options like using `mmap` allocations as its backing memory.

Alignment applies to the start of the allocation. Actual SIMD performance still depends on element layout, access patterns and the generated instructions.

`Vec64` is the foundational buffer type used by [Minarrow](https://github.com/SpaceCell/minarrow), a typed, Arrow-compatible columnar data library for Rust.

## Installation

```toml
[dependencies]
vec64 = "0.6"
```

## Usage

```rust
use vec64::{vec64, Vec64};

let mut values = Vec64::new();
values.push(42);

let values = vec64![1, 2, 3, 4, 5];

let values = Vec64::from_slice(&[1, 2, 3]);
```

`Vec64` provides the stable methods of `Vec` with the same names and signatures.

## Layout

1. `Vec64<T>` is `#[repr(C)]`, and stores its pointer, length and capacity in that order. Code built with another compiler, or written in C, can read a `Vec64` in place:

```c
struct vec64_f64 {
    const double *ptr;
    size_t len;
    size_t cap;
};
```

2. `CVec` is a drop in replacement for `Vec` intended to sit on structs only for the consistent C-ABI layout but otherwise 'be' a `Vec` at zero-cost once passed by from_raw_parts. It is for small allocations where the 64 bytes pads memory too much. 

## License

Copyright Peter G. Bower 2025-2027.

Licensed under the Apache License 2.0.

## SpaceCell

`Vec64` is from [SpaceCell](https://spacecell.com) and forms part of its open-source foundation for high-performance data computing.
