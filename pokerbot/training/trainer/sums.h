/* Sums over the hands that an opponent can hold, and taking out luck. */

#ifndef POKERBOT_TRAINER_SUMS_H
#define POKERBOT_TRAINER_SUMS_H

#include "lanes.h"

/* Sums over hands. The other player cannot hold my cards, so hands that share one of them are left
   out with a sum for each card. My exact hand is then taken out twice, and put back. */

static void add_up(const Board *b, const Lanes *reach, int hands, Totals *t) {
    Lanes all = {0};
    memset(t->by_card, 0, sizeof t->by_card);
    for (int h = 0; h < hands; h++) {
        all += reach[h];
        t->by_card[b->high[h]] += reach[h];
        t->by_card[b->low[h]] += reach[h];
    }
    t->all = all;
}
INLINE Lanes without(const Board *b, const Totals *t, int h) {
    return t->all - t->by_card[b->high[h]] - t->by_card[b->low[h]];
}
INLINE Lanes against(const Board *b, const Totals *t, const Lanes *reach, int h) {
    return without(b, t, h) + reach[h];
}

/* What each hand wins from the hands in `reach` at a showdown. */
static void showdown(const Board *b, Lanes amount, const Lanes *reach, Lanes *values) {
    Totals t, weaker = {{0}, {{0}}};
    add_up(b, reach, HANDS, &t);
    for (int e = 0, start = 0; e < b->end_count; start = b->ends[e++]) {
        const int end = b->ends[e];
        for (int h = start; h < end; h++) values[h] = without(b, &weaker, h);
        for (int h = start; h < end; h++) {
            weaker.all += reach[h];
            weaker.by_card[b->high[h]] += reach[h];
            weaker.by_card[b->low[h]] += reach[h];
        }
        /* Weaker minus stronger hands = weaker, plus weaker or equal, minus all. */
        for (int h = start; h < end; h++)
            values[h] = amount * (values[h] + without(b, &weaker, h) - without(b, &t, h));
    }
}

/* The luck of the cards to come. A hand's strength in the end says a lot about what it wins in this
   round. We learn how much from the rounds before, and take that out of its value, less the average
   of the same number over all cards that could come. So the value stays right on average, whatever
   we learned, but it changes much less from round to round. */
static void remove_luck(const Work *w, int s, Luck *luck, const Lanes *reach, Lanes *values) {
    const Job *job = w->job;
    const Board *b = &w->board;
    Totals t;
    add_up(b, reach, s == PREFLOP ? EVERY_HAND : FLOP_HANDS, &t);
    Lanes usual[BINS], mean[HANDS]; /* by class before the flop, and by hand on it */
    for (int i = 0; i < BINS; i++) {
        const Places some = luck->weights[i] > 1e-6f;
        const Lanes ratio = luck->values[i] / choose(some, luck->weights[i], same(1));
        usual[i] = (Lanes)((Places)ratio & some);
        luck->values[i] *= (float)job->fade;
        luck->weights[i] *= (float)job->fade;
    }
    const float *chances = s == PREFLOP ? job->flop_chances : b->chances[0];
    for (int i = 0; i < (s == PREFLOP ? CLASSES : HANDS); i++, chances += BINS) {
        mean[i] = same(0);
        for (int j = 0; j < BINS; j++) mean[i] += chances[j] * usual[j];
    }
    for (int h = 0; h < HANDS; h++) {
        const int i = b->step[s][h];
        const Lanes r = against(b, &t, reach, h), value = values[h];
        values[h] = value - r * (usual[i] - mean[s == PREFLOP ? b->place[s][h] : h]);
        luck->values[i] += value * r;
        luck->weights[i] += r * r;
    }
}

#endif
