use std::env;
use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};

const DEFAULT_HUGE_PAGE_BYTES: usize = 256 * 1024;
const MIN_HUGE_PAGE_BYTES: usize = 4096;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=build_probe.rs");
    println!("cargo:rerun-if-env-changed=VEC64_HUGE_PAGE_BYTES");

    // `trusted_len` selects faster paths in std for `Vec64::splice`. `allocator_nightly`
    // enables `drain`, `splice`, `extract_if` and `peek_mut` on a `Vec` that uses the
    // allocators in this crate.
    for name in ["trusted_len", "allocator_nightly"] {
        println!("cargo:rustc-check-cfg=cfg({name})");
        if compiles_probe(name) {
            println!("cargo:rustc-cfg={name}");
        }
    }

    // Only generate the constant when the mmap feature is enabled;
    // otherwise the mmap_alloc module is not compiled and the file
    // would not be included.
    if env::var_os("CARGO_FEATURE_MMAP").is_none() {
        return;
    }

    let value: usize = match env::var("VEC64_HUGE_PAGE_BYTES") {
        Ok(raw) => raw
            .parse()
            .unwrap_or_else(|_| panic!("VEC64_HUGE_PAGE_BYTES must be a positive integer; got {raw:?}")),
        Err(_) => DEFAULT_HUGE_PAGE_BYTES,
    };

    if value < MIN_HUGE_PAGE_BYTES {
        panic!(
            "VEC64_HUGE_PAGE_BYTES must be at least {MIN_HUGE_PAGE_BYTES}; got {value}"
        );
    }
    if !value.is_power_of_two() {
        panic!("VEC64_HUGE_PAGE_BYTES must be a power of two; got {value}");
    }

    let out_dir = env::var_os("OUT_DIR").expect("OUT_DIR not set");
    let path = Path::new(&out_dir).join("huge_page.rs");
    fs::write(
        &path,
        format!("pub(crate) const HUGE_PAGE: usize = {value};\n"),
    )
    .expect("failed to write huge_page.rs");
}

/// Returns `true` if the compiler accepts the part of `build_probe.rs` that `name`
/// selects. This requires a nightly toolchain.
fn compiles_probe(name: &str) -> bool {
    let (Some(rustc), Some(out_dir)) = (env::var_os("RUSTC"), env::var_os("OUT_DIR")) else {
        return false;
    };
    Command::new(rustc)
        .args(["--edition=2024", "--emit=metadata", "--cfg", name, "build_probe.rs", "-o"])
        .arg(Path::new(&out_dir).join(format!("{name}.rmeta")))
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}
