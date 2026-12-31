#!/usr/bin/env bash
# Builds the library and the Rust program with different compiler versions, and runs
# every example against the same library.
#
# LIBRARY_RUST and PROGRAM_RUST select the Rust toolchains.
# PYTHON selects a Python interpreter that has NumPy installed.
set -euo pipefail
cd "$(dirname "$0")"

LIBRARY_RUST="${LIBRARY_RUST:-stable}"
PROGRAM_RUST="${PROGRAM_RUST:-nightly}"
PYTHON="${PYTHON:-python3}"
BUILD="$PWD/target"
LIB="$BUILD/library/release"

case "$(uname)" in
    Darwin) FILE="$LIB/libprices.dylib"; SEARCH=DYLD_LIBRARY_PATH ;;
    *) FILE="$LIB/libprices.so"; SEARCH=LD_LIBRARY_PATH ;;
esac
declare -x "$SEARCH=$LIB"

echo "Library: $(rustc "+$LIBRARY_RUST" --version)"
RUSTFLAGS="" cargo "+$LIBRARY_RUST" build --quiet --release \
    --manifest-path prices/Cargo.toml --target-dir "$BUILD/library"

echo "Program: $(rustc "+$PROGRAM_RUST" --version)"
RUSTFLAGS="-L $LIB" cargo "+$PROGRAM_RUST" run --quiet --release \
    --manifest-path rust/Cargo.toml --target-dir "$BUILD/program"

cc -std=c99 -Wall -Wextra -Werror -I ../../include -o "$BUILD/c_program" c/main.c -L "$LIB" -lprices
"$BUILD/c_program"

if "$PYTHON" -m numpy.f2py -v >/dev/null 2>&1; then
    PRICES_LIBRARY="$FILE" "$PYTHON" python/main.py
    PRICES_LIBRARY="$FILE" "$PYTHON" -m unittest discover --quiet --start-directory python
else
    echo "Python: skipped, as NumPy is not installed"
fi

if command -v go >/dev/null; then
    (cd go && CGO_LDFLAGS="-L$LIB" go run . && CGO_LDFLAGS="-L$LIB" go test ./prices)
else
    echo "Go: skipped, as it is not installed"
fi
