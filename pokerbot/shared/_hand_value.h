/* The strength of the best five-card hand in five to seven cards. Higher wins, equal ties.

   Cards are numbered like `DECK` in cards.py: 4 * rank + suit, with rank 0 for a two. */

#ifndef POKERBOT_HAND_VALUE_H
#define POKERBOT_HAND_VALUE_H

#include <stdint.h>

enum { PAIR = 1, TWO_PAIR, THREE, STRAIGHT, FLUSH, FULL_HOUSE, FOUR, STRAIGHT_FLUSH };

/* Sets of ranks are numbers with one bit for each rank. */
static inline int highest(uint32_t ranks) { return 31 - __builtin_clz(ranks); }

static inline uint32_t keep_highest(uint32_t ranks, int count) {
    while (__builtin_popcount(ranks) > count) ranks &= ranks - 1;
    return ranks;
}

/* The highest card of a straight, plus one, or 0. An ace also counts as the card below a two. */
static inline int straight(uint32_t ranks) {
    const uint32_t r = ranks << 1 | ranks >> 12;
    const uint32_t runs = r & r >> 1 & r >> 2 & r >> 3 & r >> 4;
    return runs ? highest(runs) + 4 : 0;
}

static inline int32_t hand_value(const int64_t *cards, int count) {
    uint32_t suits[4] = {0}, once = 0, twice = 0, three_times = 0, four_times = 0;
    for (int i = 0; i < count; i++) {
        const uint32_t rank = 1u << (cards[i] >> 2);
        suits[cards[i] & 3] |= rank;
        four_times |= three_times & rank;
        three_times |= twice & rank;
        twice |= once & rank;
        once |= rank;
    }
#define VALUE(kind, main, rest) ((kind) << 26 | (main) << 13 | (int32_t)(rest))
    uint32_t flush = 0;
    for (int s = 0; s < 4; s++)
        if (__builtin_popcount(suits[s]) >= 5) flush = suits[s];
    if (flush && straight(flush)) return VALUE(STRAIGHT_FLUSH, 0, straight(flush));
    if (four_times) return VALUE(FOUR, four_times, keep_highest(once & ~four_times, 1));
    if (three_times) {
        const uint32_t best = 1u << highest(three_times), pair = twice & ~best;
        if (pair) return VALUE(FULL_HOUSE, best, keep_highest(pair, 1));
    }
    if (flush) return VALUE(FLUSH, 0, keep_highest(flush, 5));
    if (straight(once)) return VALUE(STRAIGHT, 0, straight(once));
    if (three_times) return VALUE(THREE, three_times, keep_highest(once & ~three_times, 2));
    if (twice) {
        const uint32_t pairs = keep_highest(twice, 2);
        const int two = pairs & (pairs - 1) ? 1 : 0;
        return VALUE(two ? TWO_PAIR : PAIR, pairs, keep_highest(once & ~pairs, two ? 1 : 3));
    }
    return VALUE(0, 0, keep_highest(once, 5));
#undef VALUE
}

#endif
