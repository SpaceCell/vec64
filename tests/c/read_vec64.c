/* Reads a Vec64<double> in place, using only its documented layout. */
#include <stddef.h>
#include <stdint.h>

struct vec64_f64 {
    const double *ptr;
    size_t len;
    size_t cap;
};

/* Returns the fields for comparison with Rust. */
void vec64_f64_fields(const struct vec64_f64 *v, uintptr_t *ptr, size_t *len, size_t *cap) {
    *ptr = (uintptr_t)v->ptr;
    *len = v->len;
    *cap = v->cap;
}

/* Returns the index of the first element that differs from its own index
 * multiplied by `scale`, or the length when all of them match. */
size_t vec64_f64_first_mismatch(const struct vec64_f64 *v, double scale) {
    size_t i;
    for (i = 0; i < v->len; i++) {
        if (v->ptr[i] != (double)i * scale) {
            return i;
        }
    }
    return v->len;
}

size_t vec64_f64_size(void) {
    return sizeof(struct vec64_f64);
}
