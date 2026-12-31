//! Reads a `Vec64` from C while Rust is using it.
//!
//! The C source is compiled into a shared library with the system compiler
//! and loaded at runtime. It declares the layout independently of the crate.

#![cfg(all(unix, not(miri)))]

use std::ffi::{CString, c_char, c_int, c_void};
use std::mem;
use std::path::Path;
use std::process::Command;
use std::thread;

use vec64::Vec64;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

const RTLD_NOW: c_int = 2;

type Fields = unsafe extern "C" fn(*const Vec64<f64>, *mut usize, *mut usize, *mut usize);
type FirstMismatch = unsafe extern "C" fn(*const Vec64<f64>, f64) -> usize;
type Size = unsafe extern "C" fn() -> usize;

struct Reader {
    fields: Fields,
    first_mismatch: FirstMismatch,
    size: Size,
}

fn load_reader() -> Reader {
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/c/read_vec64.c");
    let library = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("libread_vec64_{}.so", std::process::id()));
    let status = Command::new("cc")
        .args(["-std=c99", "-Wall", "-Werror", "-shared", "-fPIC", "-o"])
        .arg(&library)
        .arg(&source)
        .status()
        .expect("a C compiler is required for this test");
    assert!(status.success(), "compiling {} failed", source.display());

    let path = CString::new(library.to_str().unwrap()).unwrap();
    // SAFETY: the library was built above, and each symbol has the signature
    // declared for it in the C source.
    unsafe {
        let handle = dlopen(path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null(), "loading {} failed", library.display());
        let symbol = |name: &str| {
            let address = dlsym(handle, CString::new(name).unwrap().as_ptr());
            assert!(!address.is_null(), "{name} is missing");
            address
        };
        Reader {
            fields: mem::transmute::<*mut c_void, Fields>(symbol("vec64_f64_fields")),
            first_mismatch: mem::transmute::<*mut c_void, FirstMismatch>(symbol(
                "vec64_f64_first_mismatch",
            )),
            size: mem::transmute::<*mut c_void, Size>(symbol("vec64_f64_size")),
        }
    }
}

fn assert_c_agrees(reader: &Reader, v: &Vec64<f64>, scale: f64) {
    let (mut ptr, mut len, mut cap) = (0, 0, 0);
    // SAFETY: `v` is borrowed for the duration of both calls.
    let mismatch = unsafe {
        (reader.fields)(v, &mut ptr, &mut len, &mut cap);
        (reader.first_mismatch)(v, scale)
    };
    assert_eq!(ptr, v.as_ptr() as usize);
    assert_eq!(len, v.len());
    assert_eq!(cap, v.capacity());
    assert_eq!(mismatch, v.len());
}

#[test]
fn c_reads_fields_and_values_in_place() {
    let reader = load_reader();
    // SAFETY: the function has no arguments and returns a constant.
    assert_eq!(unsafe { (reader.size)() }, mem::size_of::<Vec64<f64>>());

    let mut v: Vec64<f64> = Vec64::new();
    assert_c_agrees(&reader, &v, 1.0);

    // Growth, truncation and in-place changes are visible to C.
    for i in 0..5_000 {
        v.push(i as f64);
        if i % 500 == 0 {
            assert_c_agrees(&reader, &v, 1.0);
        }
    }
    v.truncate(1_234);
    assert_c_agrees(&reader, &v, 1.0);
    v.iter_mut().for_each(|x| *x *= 2.0);
    assert_c_agrees(&reader, &v, 2.0);

    // Rust and C read the same vector at the same time.
    thread::scope(|scope| {
        let (reader, v) = (&reader, &v);
        for _ in 0..2 {
            scope.spawn(move || (0..200).for_each(|_| assert_c_agrees(reader, v, 2.0)));
            scope.spawn(move || {
                for _ in 0..200 {
                    assert!(v.iter().enumerate().all(|(i, x)| *x == i as f64 * 2.0));
                }
            });
        }
    });
}
