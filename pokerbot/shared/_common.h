/* Small things that the C parts share. */

#ifndef POKERBOT_COMMON_H
#define POKERBOT_COMMON_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef __SSE__
#include <xmmintrin.h>
#endif

/* For functions that Python calls. native.py opens the built file directly, so it needs nothing
   that makes it a module. */
#define EXPORT __attribute__((visibility("default")))
#define INLINE static inline __attribute__((always_inline))

/* Numbers too small to matter are slow to work with, so treat them as zero in between these. */
static inline unsigned start_flushing(void) {
#ifdef __SSE__
    const unsigned before = _mm_getcsr();
    _mm_setcsr(before | 0x8040);
    return before;
#else
    return 0;
#endif
}

static inline void stop_flushing(unsigned before) {
#ifdef __SSE__
    _mm_setcsr(before);
#else
    (void)before;
#endif
}

/* For `qsort`. */
static inline int by_size(const void *a, const void *b) {
    const int64_t x = *(const int64_t *)a, y = *(const int64_t *)b;
    return (x > y) - (x < y);
}

#endif
