// Package prices provides access to price vectors in a Rust library.
package prices

/*
#cgo CFLAGS: -I${SRCDIR}/../../../../include
#cgo LDFLAGS: -lprices
#include "vec64.h"

vec64 prices_new(size_t count);
double prices_total(const vec64 *prices);
*/
import "C"

import (
	"errors"
	"iter"
	"slices"
	"unsafe"
)

// ErrMemory is returned when the Rust library cannot allocate memory.
var ErrMemory = errors.New("prices: out of memory")

const elementSize = C.size_t(unsafe.Sizeof(float64(0)))

// Prices is a list of prices in memory allocated by Rust. It is not safe for concurrent
// use.
type Prices struct {
	vec *C.vec64
}

// New returns count prices from the Rust library. Free must be called to release them.
func New(count uint32) Prices {
	vec := C.prices_new(C.size_t(count))
	return Prices{&vec}
}

// values returns the elements in place. The slice must not be exposed, as Append and
// Free invalidate it.
func (p Prices) values() []float64 {
	return unsafe.Slice((*float64)(p.vec.ptr), p.vec.len)
}

// Len returns the number of prices.
func (p Prices) Len() int {
	return int(p.vec.len)
}

// At returns the price at index i, and panics if i is out of range.
func (p Prices) At(i int) float64 {
	return p.values()[i]
}

// Set changes the price at index i, and panics if i is out of range.
func (p Prices) Set(i int, price float64) {
	p.values()[i] = price
}

// All returns an iterator over the prices.
func (p Prices) All() iter.Seq2[int, float64] {
	return func(yield func(int, float64) bool) {
		for i := 0; i < p.Len(); i++ {
			if !yield(i, p.At(i)) {
				return
			}
		}
	}
}

// Slice returns a copy of the prices.
func (p Prices) Slice() []float64 {
	return slices.Clone(p.values())
}

// Append adds prices to the end of the list. It returns ErrMemory if the list cannot
// grow, and leaves the existing prices unchanged.
func (p Prices) Append(prices ...float64) error {
	if len(prices) == 0 {
		return nil
	}
	if !C.vec64_extend(p.vec, unsafe.Pointer(&prices[0]), C.size_t(len(prices)), elementSize) {
		return ErrMemory
	}
	return nil
}

// Total returns the sum of the prices, calculated in Rust.
func (p Prices) Total() float64 {
	return float64(C.prices_total(p.vec))
}

// Free releases the memory. The list is empty afterwards, and calling Free again has no
// effect.
func (p Prices) Free() {
	C.vec64_free(p.vec, elementSize)
}
