/* Working on LANES situations at once. */

#ifndef POKERBOT_TRAINER_LANES_H
#define POKERBOT_TRAINER_LANES_H

#ifdef __AVX512F__
#include <immintrin.h>
#endif

#include "types.h"

/* Without wide registers, how functions pass such numbers may differ between compilers. Here they
   only pass them within one file. */
#pragma GCC diagnostic ignored "-Wpsabi"

INLINE Lanes same(float x) { return (Lanes){0} + x; }
INLINE Lanes choose(Places which, Lanes a, Lanes b) {
    return (Lanes)((which & (Places)a) | (~which & (Places)b));
}
INLINE Lanes above_zero(Lanes x) { return (Lanes)((Places)x & (x > 0)); }
INLINE Lanes larger(Lanes a, Lanes b) { return choose(a > b, a, b); }
INLINE Lanes move(Lanes x, Places from, Places mask) {
#ifdef __clang__
    Lanes y;
    for (int i = 0; i < LANES; i++) y[i] = x[from[i]];
#else
    const Lanes y = __builtin_shuffle(x, from);
#endif
    return (Lanes)((Places)y & mask);
}

#endif
