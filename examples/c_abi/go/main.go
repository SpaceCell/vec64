// Uses a Vec64 from a Rust library as a Go slice.
package main

import (
	"fmt"

	"example/prices"
)

func main() {
	p := prices.New(4)
	defer p.Free()

	p.Append(250, 101.5, 98)
	values := p.Slice()
	values[0] = 99

	fmt.Printf("Go: %d prices, total %g\n", len(values), p.Total())
}
