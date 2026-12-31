// Uses a Vec64 from a Rust library as a Go slice, without copying.
package main

/*
#cgo CFLAGS: -I${SRCDIR}/../../../include
#cgo LDFLAGS: -lprices
#include "vec64.h"

vec64 prices_new(size_t count);
double prices_total(const vec64 *prices);
*/
import "C"

import (
	"fmt"
	"log"
	"unsafe"
)

const size = C.size_t(unsafe.Sizeof(float64(0)))

func main() {
	prices := C.prices_new(4)
	defer C.vec64_free(&prices, size)

	extra := []float64{250, 101.5, 98}
	if !C.vec64_extend(&prices, unsafe.Pointer(&extra[0]), C.size_t(len(extra)), size) {
		log.Fatal("out of memory")
	}

	// The slice is valid until the vector grows or is freed.
	values := unsafe.Slice((*float64)(prices.ptr), prices.len)
	values[0] = 99

	fmt.Printf("Go: %d prices, total %g\n", len(values), float64(C.prices_total(&prices)))
}
