/* C interface for Vec64, a vector with 64-byte aligned memory. */
#ifndef VEC64_H
#define VEC64_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* C layout of Vec64<T>, for any element type. */
typedef struct {
    void *ptr;  /* first element, never null */
    size_t len; /* number of elements */
    size_t cap; /* number of elements that fit without growing */
} vec64;

/*
 * Pass the size of the element type as `element_size`, for example sizeof(double).
 *
 * The bool functions return false when memory is unavailable or a position is out of
 * range, and leave the vector unchanged.
 *
 * Values to add can come from the same vector. The outputs of vec64_clone and
 * vec64_split_off must be uninitialised or empty, as their contents are not freed.
 */

/* Creating and freeing */
vec64 vec64_new(void);
bool vec64_clone(vec64 *copy, const vec64 *vec, size_t element_size);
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

/* Removing elements. The element is written to `value`, which can be NULL in vec64_remove. */
bool vec64_pop(vec64 *vec, void *value, size_t element_size);
bool vec64_remove(vec64 *vec, size_t index, void *value, size_t element_size);
bool vec64_delete_range(vec64 *vec, size_t start, size_t end, size_t element_size);
bool vec64_split_off(vec64 *vec, size_t at, vec64 *tail, size_t element_size);
void vec64_truncate(vec64 *vec, size_t len);

/* Suppress unused function warnings from VEC64_DEFINE. */
#if defined(__GNUC__) || defined(__clang__)
#define VEC64_INLINE static inline __attribute__((unused))
#else
#define VEC64_INLINE static inline
#endif

/*
 * Typed vectors:
 *
 *     vec64_f64 prices;
 *     vec64_f64_init(&prices);
 *     vec64_f64_push(&prices, 250.0);
 *     prices.ptr[0] = 99.0;
 *     vec64_f64_free(&prices);
 *
 * Use VEC64_DEFINE for other element types, for example
 * VEC64_DEFINE(vec64_point, struct point).
 */
#define VEC64_DEFINE(name, type)                                                           \
    typedef struct {                                                                       \
        type *ptr;                                                                         \
        size_t len;                                                                        \
        size_t cap;                                                                        \
    } name;                                                                                \
    VEC64_INLINE void name##_init(name *vec) {                                             \
        vec64 empty = vec64_new();                                                         \
        vec->ptr = (type *)empty.ptr;                                                      \
        vec->len = empty.len;                                                              \
        vec->cap = empty.cap;                                                              \
    }                                                                                      \
    VEC64_INLINE bool name##_clone(name *copy, const name *vec) {                          \
        return vec64_clone((vec64 *)copy, (const vec64 *)vec, sizeof(type));               \
    }                                                                                      \
    VEC64_INLINE void name##_free(name *vec) {                                             \
        vec64_free((vec64 *)vec, sizeof(type));                                            \
    }                                                                                      \
    VEC64_INLINE bool name##_reserve(name *vec, size_t additional) {                       \
        return vec64_reserve((vec64 *)vec, additional, sizeof(type));                      \
    }                                                                                      \
    VEC64_INLINE void name##_shrink_to_fit(name *vec) {                                    \
        vec64_shrink_to_fit((vec64 *)vec, sizeof(type));                                   \
    }                                                                                      \
    VEC64_INLINE bool name##_push(name *vec, type value) {                                 \
        return vec64_push((vec64 *)vec, &value, sizeof(type));                             \
    }                                                                                      \
    VEC64_INLINE bool name##_extend(name *vec, const type *elements, size_t count) {       \
        return vec64_extend((vec64 *)vec, elements, count, sizeof(type));                  \
    }                                                                                      \
    VEC64_INLINE bool name##_insert(name *vec, size_t index, type value) {                 \
        return vec64_insert((vec64 *)vec, index, &value, sizeof(type));                    \
    }                                                                                      \
    VEC64_INLINE bool name##_append(name *vec, name *other) {                              \
        return vec64_append((vec64 *)vec, (vec64 *)other, sizeof(type));                   \
    }                                                                                      \
    VEC64_INLINE bool name##_resize(name *vec, size_t len, type value) {                   \
        return vec64_resize((vec64 *)vec, len, &value, sizeof(type));                      \
    }                                                                                      \
    VEC64_INLINE bool name##_pop(name *vec, type *value) {                                 \
        return vec64_pop((vec64 *)vec, value, sizeof(type));                               \
    }                                                                                      \
    VEC64_INLINE bool name##_remove(name *vec, size_t index, type *value) {                \
        return vec64_remove((vec64 *)vec, index, value, sizeof(type));                     \
    }                                                                                      \
    VEC64_INLINE bool name##_delete_range(name *vec, size_t start, size_t end) {           \
        return vec64_delete_range((vec64 *)vec, start, end, sizeof(type));                 \
    }                                                                                      \
    VEC64_INLINE bool name##_split_off(name *vec, size_t at, name *tail) {                 \
        return vec64_split_off((vec64 *)vec, at, (vec64 *)tail, sizeof(type));             \
    }                                                                                      \
    VEC64_INLINE void name##_truncate(name *vec, size_t len) {                             \
        vec64_truncate((vec64 *)vec, len);                                                 \
    }

VEC64_DEFINE(vec64_f32, float)
VEC64_DEFINE(vec64_f64, double)
VEC64_DEFINE(vec64_i32, int32_t)
VEC64_DEFINE(vec64_i64, int64_t)
VEC64_DEFINE(vec64_u8, uint8_t)
VEC64_DEFINE(vec64_u32, uint32_t)
VEC64_DEFINE(vec64_u64, uint64_t)

#ifdef __cplusplus
}
#endif

#endif
