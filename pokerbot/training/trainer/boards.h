/* What a board means for every hand: its strength and its groups. */

#ifndef POKERBOT_TRAINER_BOARDS_H
#define POKERBOT_TRAINER_BOARDS_H

#include "types.h"
#include "../../shared/_hand_value.h"

/* The number of a hand among those that avoid the first `count` cards of a board. */
static inline int hand_number(int a, int b, const uint8_t *board, int count) {
    int x = a, y = b;
    for (int i = 0; i < count; i++) x -= board[i] < a, y -= board[i] < b;
    return x > y ? x * (x - 1) / 2 + y : y * (y - 1) / 2 + x;
}

/* Sorts the hands that avoid five cards from weak to strong. The last two bytes of each are its
   cards. Neighbours among equal hands seldom share a card, because their sums would have to wait
   for each other. */
static void sort_hands(const uint8_t *board, int64_t *order) {
    int64_t cards[7];
    uint64_t used = 0;
    int n = 0;
    for (int i = 0; i < 5; i++) cards[i] = board[i], used |= (uint64_t)1 << board[i];
    for (int high = 1; high < 52; high++)
        for (int low = 0; low < high && !(used >> high & 1); low++) {
            if (used >> low & 1) continue;
            cards[5] = high;
            cards[6] = low;
            order[n++] = (int64_t)hand_value(cards, 7) << 24 | ((high - low) & 3) << 22 |
                         (high >> 2) << 18 | (high & 3) << 16 | high << 8 | low;
        }
    qsort(order, n, sizeof *order, by_size);
}

/* For sorted hands: the opponent's hands that each one beats, minus those that beat it. Also where
   runs of equal hands end, and returns how many runs there are. */
static int margins(const int64_t *order, int32_t *ends, int32_t *margin) {
    int all[52] = {0}, weaker[52] = {0}, count = 0;
    for (int h = 0; h < HANDS; h++) all[order[h] >> 8 & 255]++, all[order[h] & 255]++;
    for (int start = 0, end; start < HANDS; start = end) {
        int equal[52] = {0};
        for (end = start; end < HANDS && order[end] >> 24 == order[start] >> 24; end++)
            equal[order[end] >> 8 & 255]++, equal[order[end] & 255]++;
        ends[count++] = end;
        for (int h = start; h < end; h++) {
            margin[h] = start - (HANDS - end);
            for (int shift = 0; shift <= 8; shift += 8) {
                const int c = order[h] >> shift & 255;
                margin[h] -= weaker[c] - (all[c] - weaker[c] - equal[c]);
            }
        }
        for (int c = 0; c < 52; c++) weaker[c] += equal[c];
    }
    return count;
}

/* The step of strength of a margin. */
static inline int step_of(int margin) {
    return (margin + MAX_MARGIN) * BINS / (2 * MAX_MARGIN + 1);
}

/* Lists the groups on this board in order, and gives each hand the place of its own. */
static void find_groups(Board *b, int s, int hands, const uint16_t *group) {
    uint64_t seen[MOST_GROUPS / 64] = {0};
    int first[MOST_GROUPS / 64], n = 0;
    for (int h = 0; h < hands; h++) seen[group[h] >> 6] |= (uint64_t)1 << (group[h] & 63);
    for (int i = 0; i < MOST_GROUPS / 64; i++) {
        first[i] = n;
        for (uint64_t left = seen[i]; left; left &= left - 1)
            b->groups[s][n++] = 64 * i + __builtin_ctzll(left);
    }
    b->count[s] = n;
    for (int i = 0; i < SOON; i++) b->groups[s][n + i] = b->groups[s][n - 1]; /* to look ahead */
    for (int h = 0; h < hands; h++) {
        const uint64_t below = ((uint64_t)1 << (group[h] & 63)) - 1;
        b->place[s][h] = first[group[h] >> 6] + __builtin_popcountll(seen[group[h] >> 6] & below);
    }
}

/* Puts the hands in the order that `Board` describes. The first of them are sorted already. */
static void list_hands(Board *b, const uint8_t *board, const int64_t *order) {
    int n = 0;
    for (; n < HANDS; n++) b->high[n] = order[n] >> 8, b->low[n] = order[n];
    for (int part = 0; part < 2; part++) /* ruled out later, and then by the flop */
        for (int high = 1; high < 52; high++)
            for (int low = 0; low < high; low++) {
                int on_flop = 0, later = 0;
                for (int i = 0; i < 5; i++) {
                    const int here = board[i] == high || board[i] == low;
                    if (i < 3) on_flop |= here; else later |= here;
                }
                if (part ? !on_flop : on_flop || !later) continue;
                b->high[n] = high;
                b->low[n++] = low;
            }
}

/* Each hand's group on the turn. The groups are stored for one board of each set that differs only
   by suits, so the suits are changed to those of that board. */
static void turn_groups(const Job *job, const Board *b, const uint8_t *board, uint16_t *group) {
    const uint32_t change = job->turns[b->flop * 52 + board[3]];
    const uint8_t *suits = job->suits + 4 * (change & 31);
    const uint16_t *groups = job->turn_groups + (int64_t)(change >> 5) * TURN_HANDS;
    uint8_t there[4];
#define CHANGE(card) (((card) & ~3) | suits[(card) & 3])
    for (int i = 0; i < 4; i++) there[i] = CHANGE(board[i]);
    for (int h = 0; h < HANDS; h++)
        group[h] = groups[hand_number(CHANGE(b->high[h]), CHANGE(b->low[h]), there, 4)];
#undef CHANGE
}

/* Fills in `board` for these cards. */
static void set_board(Work *w, int flop, int turn, int river) {
    const Job *job = w->job;
    Board *b = &w->board;
    const uint8_t *f = job->flops + 3 * flop, board[5] = {f[0], f[1], f[2], turn, river};
    int64_t order[HANDS];
    int32_t margin[HANDS];
    int32_t number[FLOP_HANDS]; /* of each hand among those of all flops */
    uint16_t group[FLOP_HANDS];
    b->flop = flop;
    sort_hands(board, order);
    b->end_count = margins(order, b->ends, margin);
    list_hands(b, board, order);

    for (int h = 0; h < EVERY_HAND; h++)
        b->place[PREFLOP][h] = job->preflop_groups[hand_number(b->high[h], b->low[h], board, 0)];
    for (int h = 0; h < FLOP_HANDS; h++) {
        number[h] = flop * FLOP_HANDS + hand_number(b->high[h], b->low[h], board, 3);
        group[h] = job->flop_groups[number[h]] - job->flop_starts[flop];
    }
    find_groups(b, FLOP, FLOP_HANDS, group);
    turn_groups(job, b, board, group);
    find_groups(b, TURN, HANDS, group);
    for (int h = 0; h < HANDS; h++) group[h] = job->river_groups[margin[h] + MAX_MARGIN];
    find_groups(b, RIVER, HANDS, group);

    for (int h = 0; h < HANDS; h++) {
        b->step[PREFLOP][h] = job->flop_steps[number[h]];
        b->step[FLOP][h] = step_of(margin[h]);
        const uint16_t *ends = job->ends + (int64_t)number[h] * BINS;
        for (int i = 0; i < BINS; i++) b->chances[h][i] = ends[i] * (1.f / HANDS);
    }
}

#endif
