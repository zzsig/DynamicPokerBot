/* The betting on the flop, hand by hand, with all that follows. */

#ifndef POKERBOT_TRAINER_FLOP_H
#define POKERBOT_TRAINER_FLOP_H

#include "sums.h"
#include "tables.h"
#include "turn_and_river.h"

/* Down from a spot: how often its player takes each act, and how often hands get to what follows.
   `r0` and `r1` are the reach of each player. */
static void down_flop(Work *w, int number, const Lanes *r0, const Lanes *r1, const Totals *totals) {
    const Board *b = &w->board;
    const Spot *spot = &w->job->street[FLOP].spots[number];
    const Act *acts = w->job->street[FLOP].acts + spot->act;
    const int me = spot->player, count = spot->count;
    State *st = &w->states[FLOP][number];
    st->reach[0] = r0;
    st->reach[1] = r1;
    st->totals = totals;
    st->shares = take_lanes(w, b->count[FLOP] * count);
    set_shares(w, FLOP, spot, st->shares);
    for (int a = 0; a < count; a++) {
        if (!(acts[a].kinds & (GOES_ON | NEXT_STREET))) continue;
        Lanes *after = st->after[a] = take_lanes(w, FLOP_HANDS);
        for (int h = 0; h < FLOP_HANDS; h++)
            after[h] = st->reach[me][h] * st->shares[b->place[FLOP][h] * count + a];
        if (!(acts[a].kinds & GOES_ON)) continue;
        Totals *t = NULL;
        if (me != w->learner) {
            t = take(w, sizeof *t);
            add_up(b, after, HANDS, t);
        }
        down_flop(w, acts[a].child, me ? r0 : after, me ? after : r1, t);
    }
}

/* What the learner wins where an act ends the hand because its player folds. */
static void fold_flop(Work *w, const State *st, const Lanes amount, int me, const Target *act) {
    const Board *b = &w->board;
    const int32_t *place = b->place[FLOP];
    if (me == w->learner) {
        const Lanes *theirs = st->reach[!me];
        for (int h = 0; h < HANDS; h++)
            give(act, NULL, h, place[h], -amount * against(b, st->totals, theirs, h));
    } else {
        Totals t;
        Lanes *folded = take_lanes(w, HANDS);
        for (int h = 0; h < HANDS; h++)
            folded[h] = st->reach[me][h] * act->shares[place[h] * act->count];
        add_up(b, folded, HANDS, &t);
        for (int h = 0; h < HANDS; h++)
            give(act, NULL, h, place[h], amount * against(b, &t, folded, h));
    }
}

/* Back up from a spot: what the learner wins, and learning. */
static void up_flop(Work *w, int number, const Target *to) {
    const Street *street = &w->job->street[FLOP];
    const Spot *spot = &street->spots[number];
    const Act *acts = street->acts + spot->act;
    const State *st = &w->states[FLOP][number];
    const int32_t *place = w->board.place[FLOP];
    const int count = spot->count, me = spot->player;
    const int64_t used = w->used;
    Lanes *values = take_zeros(w, HANDS);
    Lanes *worth = me == w->learner ? take_zeros(w, w->board.count[FLOP] * count) : NULL;
    for (int a = 0; a < count; a++) {
        const Target act = {values, worth ? worth + a : NULL, st->shares + a, count, 0};
        if (acts[a].kinds & FOLDS) fold_flop(w, st, acts[a].amount, me, &act);
        if (acts[a].kinds & NEXT_STREET)
            for (int n = 0; n < acts[a].links; n++) {
                const Link *l = &street[1].links[street->act_links[acts[a].child + n]];
                const Lanes *out = w->turn_out[l->batch];
                for (int h = 0; h < HANDS; h++)
                    give(&act, NULL, h, place[h], move(out[h], l->to, l->to_mask));
            }
        if (acts[a].kinds & GOES_ON) up_flop(w, acts[a].child, &act);
    }
    for (int h = 0; h < HANDS; h++) give(to, NULL, h, place[h], values[h]);
    if (worth) learn_from(w, FLOP, spot, st->shares, worth, st->reach[me], HANDS);
    w->used = used;
}

/* The flop and all that follows, for one batch of ways into it. `in` is how often each player gets
   there with each hand, and `out` gets what the learner's hands win. */
static void play_flop(Work *w, const Batch *batch, Lanes *const in[2], Lanes *out) {
    const Street *street = &w->job->street[FLOP], *next = street + 1;
    const int learner = w->learner;
    Totals *totals = take(w, sizeof *totals);
    add_up(&w->board, in[!learner], HANDS, totals);
    down_flop(w, batch->root, in[0], in[1], totals);
    for (int k = batch->kids; k < batch->kids + batch->kid_count; k++) {
        const int64_t used = w->used;
        const Batch *kid = &next->batches[k];
        Lanes *reach[2] = {take_lanes(w, FLOP_HANDS), take_lanes(w, FLOP_HANDS)};
        for (int n = 0; n < kid->link_count; n++) {
            const Link *l = &next->links[kid->links + n];
            for (int p = 0; p < 2; p++)
                collect(l, n, reach[p], reach_after(w, FLOP, l, p), FLOP_HANDS);
        }
        Lanes *values = w->turn_out[k], *theirs = reach[!learner];
        if (kid->root == ALL_IN) showdown(&w->board, kid->amounts[learner], theirs, values);
        else play_turn(w, kid, reach, values);
        remove_luck(w, FLOP, &w->luck[2 * (street->batch_count + k) + learner], theirs, values);
        w->used = used;
    }
    const Target to = {.values = out, .start = 1};
    up_flop(w, batch->root, &to);
}

#endif
