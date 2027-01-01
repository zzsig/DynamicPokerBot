/* Reading the tables, and learning from what each act won. */

#ifndef POKERBOT_TRAINER_TABLES_H
#define POKERBOT_TRAINER_TABLES_H

#include "lanes.h"

/* An act has a row for each group, with a number for each lane that has the action. On
   the flop, everything about one flop lies together. */

INLINE float *rows_of(const Work *w, float *table, int s, const Act *a) {
    const Street *street = &w->job->street[s];
    if (s != FLOP) return table + a->first * street->groups;
    const int32_t *start = w->job->flop_starts + w->board.flop;
    return table + start[0] * street->width + a->first * (start[1] - start[0]);
}
INLINE Lanes read_row(const float *p, int width) {
#ifdef __AVX512F__
    return (Lanes)_mm512_maskz_loadu_ps((1u << width) - 1, p);
#else
    Lanes x = {0};
    memcpy(&x, p, width * sizeof(float));
    return x;
#endif
}
INLINE void write_row(float *p, int width, Lanes x) {
#ifdef __AVX512F__
    _mm512_mask_storeu_ps(p, (1u << width) - 1, (__m512)x);
#else
    memcpy(p, &x, width * sizeof(float));
#endif
}

/* How often each group takes each action: in proportion to its regrets above zero. */
static void set_shares(const Work *w, int s, const Spot *spot, Lanes *shares) {
    const Act *acts = w->job->street[s].acts + spot->act;
    const int count = spot->count, groups = w->board.count[s];
    const int32_t *group = w->board.groups[s];
    const float *rows[MOST_ACTIONS];
    for (int a = 0; a < count; a++) rows[a] = rows_of(w, w->job->street[s].regrets, s, &acts[a]);
    for (int g = 0; g < groups; g++, shares += count) {
        Lanes sum = {0};
        for (int a = 0; a < count; a++) {
            const int64_t width = acts[a].width;
            __builtin_prefetch(rows[a] + group[g + SOON] * width);
            shares[a] = above_zero(read_row(rows[a] + group[g] * width, width));
            sum += shares[a];
        }
        const Places some = sum > 0;
        const Lanes scale = 1 / choose(some, sum, same(1));
        for (int a = 0; a < count; a++) shares[a] = choose(some, shares[a] * scale, acts[a].even);
    }
}

/* Learning. An action's regret grows by how much better it was than what was played. Below zero it
   fades. `worth` is what each action won, and `own` the reach of each group. */
static void learn(const Work *w, int s, const Spot *spot, const Lanes *shares, const Lanes *worth,
                  const Lanes *own) {
    const Street *street = &w->job->street[s];
    const Act *acts = street->acts + spot->act;
    const int count = spot->count, groups = w->board.count[s];
    const int32_t *group = w->board.groups[s];
    const float weight = w->weight[s], below = w->job->below;
    float *rows[MOST_ACTIONS], *played[MOST_ACTIONS];
    for (int a = 0; a < count; a++) {
        rows[a] = rows_of(w, street->regrets, s, &acts[a]);
        played[a] = rows_of(w, street->played, s, &acts[a]);
    }
    for (int g = 0; g < groups; g++, shares += count, worth += count) {
        Lanes mean = {0};
        for (int a = 0; a < count; a++) mean += shares[a] * worth[a];
        for (int a = 0; a < count; a++) {
            const int64_t width = acts[a].width;
            __builtin_prefetch(rows[a] + group[g + SOON] * width, 1);
            float *p = rows[a] + group[g] * width;
            const Lanes regret = read_row(p, width) + (worth[a] - mean);
            write_row(p, width, choose(regret > 0, regret, regret * below));
        }
        for (int a = 0; a < count; a++) {
            const int64_t width = acts[a].width;
            __builtin_prefetch(played[a] + group[g + SOON] * width, 1);
            float *p = played[a] + group[g] * width;
            write_row(p, width, read_row(p, width) + weight * own[g] * shares[a]);
        }
    }
}

/* Learning at a spot of the learner. `reach` has a number for each hand on the flop, and for each
   kind on the turn and river. */
static void learn_from(Work *w, int s, const Spot *spot, const Lanes *shares,
                          const Lanes *worth, const Lanes *reach, int count) {
    const int32_t *place = s == FLOP ? w->board.place[s] : w->kinds.place[s];
    Lanes *own = take_zeros(w, w->board.count[s]);
    for (int h = 0; h < count; h++) own[place[h]] += reach[h];
    learn(w, s, spot, shares, worth, own);
}

/* Hands on what the learner wins with number `i`, a hand or an item. */
INLINE void give(const Target *to, const Lanes *part, int i, int group, Lanes value) {
    if (to->worth) {
        const int n = group * to->count;
        to->worth[n] += part ? value * part[i] : value;
        to->values[i] += to->shares[n] * value;
    } else if (to->start)
        to->values[i] = value;
    else
        to->values[i] += value;
}

#endif
