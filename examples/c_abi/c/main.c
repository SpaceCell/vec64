/* Uses a Vec64 from a Rust library in place. */
#include <stdio.h>

#include "vec64.h"

vec64 prices_new(size_t count);
double prices_total(const vec64 *prices);

int main(void) {
    vec64 prices = prices_new(4);

    /* The elements are an ordinary C array. */
    double *values = prices.ptr;
    values[0] = 99.0;

    double extra[] = {250.0, 101.5, 98.0};
    if (!vec64_extend(&prices, extra, 3, sizeof(double))) return 1;

    printf("C: %zu prices, total %g\n", prices.len, prices_total(&prices));
    vec64_free(&prices, sizeof(double));
    return 0;
}
