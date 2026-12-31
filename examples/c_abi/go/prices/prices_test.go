package prices

import (
	"slices"
	"testing"
)

func TestAppendAndSet(t *testing.T) {
	p := New(2)
	defer p.Free()
	if err := p.Append(1, 2, 3); err != nil {
		t.Fatal(err)
	}
	p.Set(0, 9)
	if got, want := p.Slice(), []float64{9, 100.5, 1, 2, 3}; !slices.Equal(got, want) {
		t.Fatalf("got %v, want %v", got, want)
	}
	if p.Total() != 115.5 {
		t.Fatalf("total %v", p.Total())
	}
	for i, price := range p.All() {
		if price != p.At(i) {
			t.Fatalf("price %d is %v", i, price)
		}
	}
}

func TestSlicesAreIndependent(t *testing.T) {
	p := New(3)
	before := p.Slice()
	for range 1000 {
		if err := p.Append(p.Slice()[:3]...); err != nil {
			t.Fatal(err)
		}
	}
	p.Free()
	if !slices.Equal(before, []float64{100, 100.5, 101}) {
		t.Fatalf("slice changed to %v", before)
	}
}

func TestUseAfterFree(t *testing.T) {
	p := New(3)
	copied := p
	p.Free()
	copied.Free()
	if copied.Len() != 0 || len(copied.Slice()) != 0 || copied.Total() != 0 {
		t.Fatal("freed list is not empty")
	}
	defer func() {
		if recover() == nil {
			t.Fatal("At did not check the index")
		}
	}()
	copied.At(0)
}
