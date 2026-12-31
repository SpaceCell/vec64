/* C interface for Vec64, a vector with 64-byte aligned memory. */
#ifndef VEC64_H
#define VEC64_H

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Matches the layout of Vec64<T> for every element type. */
typedef struct {
    void *ptr;  /* first element, never null */
    size_t len; /* number of elements */
    size_t cap; /* number of elements that fit without growing */
} vec64;

/*
 * `element_size` is the size of each element, for example sizeof(double).
 *
 * Functions that return bool return false and leave the vector unchanged when memory is
 * not available or a position is out of range. Pointers to values and elements must not
 * refer to the memory of the vector that is being changed.
 */

/* Creating and freeing */
vec64 vec64_new(void);
bool vec64_clone(const vec64 *vec, vec64 *copy, size_t element_size);
void vec64_free(vec64 *vec, size_t element_size);

/* Capacity */
bool vec64_reserve(vec64 *vec, size_t additional, size_t element_size);
void vec64_shrink_to_fit(vec64 *vec, size_t element_size);

/* Adding elements */
bool vec64_push(vec64 *vec, const void *value, size_t element_size);
bool vec64_extend(vec64 *vec, const void *elements, size_t count, size_t element_size);
bool vec64_insert(vec64 *vec, size_t index, const void *value, size_t element_size);
bool vec64_append(vec64 *vec, vec64 *other, size_t element_size);
bool vec64_resize(vec64 *vec, size_t len, const void *value, size_t element_size);

/* Removing elements. `value` receives the element, and can be NULL for vec64_remove. */
bool vec64_pop(vec64 *vec, void *value, size_t element_size);
bool vec64_remove(vec64 *vec, size_t index, void *value, size_t element_size);
bool vec64_delete_range(vec64 *vec, size_t start, size_t end, size_t element_size);
bool vec64_split_off(vec64 *vec, size_t at, vec64 *tail, size_t element_size);
void vec64_truncate(vec64 *vec, size_t len);

#ifdef __cplusplus
}
#endif

#endif
