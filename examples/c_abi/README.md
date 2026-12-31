# Sharing a `Vec64` with other compilers and languages

`Vec64` has a fixed C layout, which allows separately built programs to use the same vector in place. This example builds one Rust library, and shares its vectors with programs in Rust, C, Python and Go.

```bash
./run.sh
```

| Program | Uses the vector as |
|---|---|
| `rust/` | A `Vec64<f64>`, built with a different compiler version |
| `c/` | A `double` array |
| `python/` | A NumPy array |
| `go/` | A `[]float64` slice. The calls to Rust are in the `prices` package |

The library in `prices/` enables the `c_api` feature. This provides the functions in [`vec64.h`](../../include/vec64.h), which C, Python and Go use to add and remove elements and to free the memory.

## Requirements

- **Elements need a fixed layout.** Numbers and `#[repr(C)]` structs are supported. Types that own other memory, such as `String`, are not.
- **Both sides need the same allocator.** Memory can be freed by either side when they use the same global allocator and the same `vec64` features, such as `mmap`.
- **Arrays and slices are only valid until the vector grows or is freed.** Request the pointer again after adding elements.
