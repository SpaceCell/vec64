// Shares prices between Go and a Rust library.
package main

import (
	"fmt"
	"log"

	"example/prices"
)

func main() {
	p := prices.New(4)
	defer p.Free()

	if err := p.Append(250, 101.5, 98); err != nil {
		log.Fatal(err)
	}
	p.Set(0, 99)

	fmt.Printf("Go: %d prices, total %g\n", p.Len(), p.Total())
}
