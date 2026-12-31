// Package prices provides the vectors of a Rust library as Go slices, without copying.
package prices

/*
#cgo CFLAGS: -I${SRCDIR}/../../../../include
#cgo LDFLAGS: -lprices
#include "vec64.h"

vec64 prices_new(size_t count);
double prices_total(const vec64 *prices);
*/
import "C"

import "unsafe"

const elementSize = C.size_t(unsafe.Sizeof(float64(0)))

// Prices is a vector of float64 in memory that Rust owns.
type Prices struct {
	vec C.vec64
}

// New creates count prices. Call Free to release the memory.
func New(count int) *Prices {
	return &Prices{C.prices_new(C.size_t(count))}
}

// Append adds values to the end. It panics if the memory is not available, as the
// built-in append does.
func (p *Prices) Append(values ...float64) {
	data := unsafe.Pointer(unsafe.SliceData(values))
	if !C.vec64_extend(&p.vec, data, C.size_t(len(values)), elementSize) {
		panic("prices: out of memory")
	}
}

// Slice returns the prices in place. The slice is valid until the next call to Append
// or Free.
func (p *Prices) Slice() []float64 {
	return unsafe.Slice((*float64)(p.vec.ptr), p.vec.len)
}

// Total returns the sum, which the Rust library calculates.
func (p *Prices) Total() float64 {
	return float64(C.prices_total(&p.vec))
}

// Free releases the memory and leaves the vector empty.
func (p *Prices) Free() {
	C.vec64_free(&p.vec, elementSize)
}
