/* Uses a Vec64 from a Rust library in place. */
#include <stdio.h>

#include "vec64.h"

vec64_f64 prices_new(size_t count);
double prices_total(const vec64_f64 *prices);

int main(void) {
    vec64_f64 prices = prices_new(4);

    double extra[] = {101.5, 98.0};
    if (!vec64_f64_push(&prices, 250.0) || !vec64_f64_extend(&prices, extra, 2)) return 1;

    /* The elements are an ordinary C array. */
    prices.ptr[0] = 99.0;

    printf("C: %zu prices, total %g\n", prices.len, prices_total(&prices));
    vec64_f64_free(&prices);
    return 0;
}
