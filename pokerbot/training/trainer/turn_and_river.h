/* The betting on the turn and river, by kinds of hands. */

#ifndef POKERBOT_TRAINER_TURN_AND_RIVER_H
#define POKERBOT_TRAINER_TURN_AND_RIVER_H

#include "kinds.h"
#include "tables.h"

/* Down from a spot on the turn, as `down_flop` does by hand. */
static void down_turn(Work *w, int number, const Lanes *r0, const Lanes *r1) {
    const Spot *spot = &w->job->street[TURN].spots[number];
    const Act *acts = w->job->street[TURN].acts + spot->act;
    const int32_t *place = w->kinds.place[TURN];
    const int me = spot->player, count = spot->count;
    State *st = &w->states[TURN][number];
    st->reach[0] = r0;
    st->reach[1] = r1;
    st->shares = take_lanes(w, w->board.count[TURN] * count);
    set_shares(w, TURN, spot, st->shares);
    for (int a = 0; a < count; a++) {
        if (!(acts[a].kinds & (GOES_ON | NEXT_STREET))) continue;
        Lanes *after = st->after[a] = take_lanes(w, w->kinds.items);
        for (int i = 0; i < w->kinds.items; i++)
            after[i] = st->reach[me][i] * st->shares[place[i] * count + a];
        if (acts[a].kinds & GOES_ON)
            down_turn(w, acts[a].child, me ? r0 : after, me ? after : r1);
    }
}

/* The last pass over a spot where the learner acts: adds what hands win that end here to `values`,
   if there are any numbers in them yet, and hands the result on. The opponent acted before, so no
   act there learns from it. `show` and `fold` are the places of these acts, or -1. The opponent's
   reach still has to be multiplied by the shares of `last`, if there is one. */
INLINE void finish_mine(const Work *w, int s, int show, int fold, const Act *acts, int count,
                        const Lanes *shares, const Lanes *reach, const Target *last,
                        const Lanes *values, Lanes *worth, const Target *to) {
    const Kinds *z = &w->kinds;
    const int32_t *place = z->place[s];
    const Lanes *part = w->start[s].part, zero = {0}, win = show < 0 ? zero : acts[show].amount;
    const Lanes lose = fold < 0 ? zero : -acts[fold].amount;
#define THEIRS(i) (last ? reach[i] * last->shares[place[i] * last->count] : reach[i])
    for (int c = 0; c < z->parts && (show >= 0 || fold >= 0); c++) {
        const int start = z->part[c], size = z->part[c + 1] - start;
        Lanes sums[HANDS + 1]; /* over those before each */
        sums[0] = zero;
        for (int i = 0; i < size; i++) sums[i + 1] = sums[i] + THEIRS(start + i);
        const Lanes all = sums[size], lost = lose * all;
        for (int i = 0; i < size; i++) {
            const int item = start + i, n = place[item] * count;
            Lanes value = values ? values[item] : zero;
            if (show >= 0) {
                const Lanes shown = win * (sums[z->before[item]] + sums[z->upto[item]] - all);
                worth[n + show] += shown * part[item];
                value += shares[n + show] * shown;
            }
            if (fold >= 0) {
                worth[n + fold] += lost * part[item];
                value += shares[n + fold] * lost;
            }
            give(to, NULL, item, 0, value);
        }
    }
    for (int i = show >= 0 || fold >= 0 ? z->tail : 0; i < z->items; i++) {
        const int n = place[i] * count;
        Lanes value = values ? values[i] : zero;
        if (fold >= 0) { /* my exact hand was taken out twice */
            const Lanes lost = lose * THEIRS(i);
            worth[n + fold] += lost * part[i];
            value += shares[n + fold] * lost;
        }
        give(to, NULL, i, 0, value);
    }
}

/* The same where the opponent acts. */
INLINE void finish_theirs(const Work *w, int s, int show, int fold, const Act *acts, int count,
                          const Lanes *shares, const Lanes *reach, const Lanes *values,
                          const Target *to) {
    const Kinds *z = &w->kinds;
    const int32_t *place = z->place[s];
    const Lanes *part = w->start[s].part, zero = {0}, win = show < 0 ? zero : acts[show].amount;
    const Lanes gain = fold < 0 ? zero : acts[fold].amount;
    for (int c = 0; c < z->parts && (show >= 0 || fold >= 0); c++) {
        const int start = z->part[c], size = z->part[c + 1] - start;
        Lanes sums[HANDS + 1], folded = zero;
        sums[0] = zero;
        for (int i = 0; i < size; i++) {
            const Lanes *share = shares + place[start + i] * count, r = reach[start + i];
            if (show >= 0) sums[i + 1] = sums[i] + r * share[show];
            if (fold >= 0) folded += r * share[fold];
        }
        const Lanes won = gain * folded;
        for (int i = 0; i < size; i++) {
            const int item = start + i;
            Lanes value = values ? values[item] : zero;
            if (show >= 0)
                value += win * (sums[z->before[item]] + sums[z->upto[item]] - sums[size]);
            if (fold >= 0) value += won;
            give(to, part, item, place[item], value);
        }
    }
    for (int i = show >= 0 || fold >= 0 ? z->tail : 0; i < z->items; i++) {
        Lanes value = values ? values[i] : zero;
        if (fold >= 0) value += gain * reach[i] * shares[place[i] * count + fold];
        give(to, part, i, place[i], value);
    }
}

/* The last pass over any spot. The compiler makes a fast version for each of these cases. */
static void finish(const Work *w, int s, int learns, int kinds, const Act *acts, int count,
                   const Lanes *shares, const Lanes *theirs, const Target *last,
                   const Lanes *values, Lanes *worth, const Target *to) {
#define FINISH(show, fold, last, values) do { \
        if (learns) \
            finish_mine(w, s, show, fold, acts, count, shares, theirs, last, values, worth, to); \
        else \
            finish_theirs(w, s, show, fold, acts, count, shares, theirs, values, to); \
    } while (0)
    const int show = kinds & SHOWS, fold = kinds & FOLDS;
    if (values) {
        if (show && fold) FINISH(0, 1, NULL, values);
        else if (show) FINISH(0, -1, NULL, values);
        else if (fold) FINISH(-1, 1, NULL, values);
        else FINISH(-1, -1, NULL, values);
    } else if (last) {
        if (show && fold) FINISH(0, 1, last, NULL);
        else FINISH(show ? 0 : -1, fold ? 1 : -1, last, NULL);
    } else if (show && fold) FINISH(0, 1, NULL, NULL);
    else FINISH(show ? 0 : -1, fold ? 1 : -1, NULL, NULL);
#undef FINISH
}

/* Hands on what the learner won on the river after an act of the turn. */
static void give_rivers(const Work *w, const Spot *spot, const Act *a, const Target *act) {
    const Kinds *z = &w->kinds;
    const Street *street = &w->job->street[TURN];
    const int32_t *place = z->place[TURN];
    for (int n = 0; n < a->links; n++) {
        const Link *l = &street[1].links[street->act_links[a->child + n]];
        const Lanes *out = w->river_out[l->batch - street->batches[spot->batch].kids];
        for (int i = 0; i < z->items; i++)
            give(act, w->start[TURN].part, i, place[i], move(out[i], l->to, l->to_mask));
    }
}

/* The items in `reach`, each multiplied by how often its group takes an act. */
static Lanes *multiply(Work *w, const Lanes *reach, int s, const Target *act, int items) {
    const int32_t *place = w->kinds.place[s];
    Lanes *after = take_lanes(w, items);
    for (int i = 0; i < items; i++) after[i] = reach[i] * act->shares[place[i] * act->count];
    return after;
}

/* Back up from a spot: what the learner wins, and learning. On the river the way down is part of
   this, so we get the reach of the learner and of the opponent. If `last` is given, the opponent's
   still has to be multiplied by its shares. */
static void up_kinds(Work *w, int s, int number, const Lanes *ours, const Lanes *theirs,
                     const Target *last, const Target *to) {
    const Kinds *z = &w->kinds;
    const Spot *spot = &w->job->street[s].spots[number];
    const Act *acts = w->job->street[s].acts + spot->act;
    const int count = spot->count, groups = w->board.count[s], learns = spot->player == w->learner;
    const int64_t used = w->used;
    int kinds = 0;
    for (int a = 0; a < count; a++) kinds |= acts[a].kinds;
    Lanes *shares;
    if (s == TURN) {
        const State *st = &w->states[s][number];
        ours = st->reach[w->learner];
        theirs = st->reach[!w->learner];
        shares = st->shares;
        last = NULL; /* it is in there already */
    } else {
        shares = take_lanes(w, groups * count);
        set_shares(w, s, spot, shares);
        if (last && kinds & GOES_ON) { /* several spots follow, so do it once for all */
            theirs = multiply(w, theirs, s, last, z->items);
            last = NULL;
        }
    }
    Lanes *worth = learns ? take_zeros(w, groups * count) : NULL;
    Lanes *values = kinds & (GOES_ON | NEXT_STREET) ? take_zeros(w, z->items) : NULL;
    for (int a = 0; a < count; a++) {
        const Target act = {values, learns ? worth + a : NULL, shares + a, count, 0};
        if (acts[a].kinds & NEXT_STREET) give_rivers(w, spot, &acts[a], &act);
        if (!(acts[a].kinds & GOES_ON)) continue;
        if (learns && s == RIVER) /* from here on, only the sums over groups need our reach */
            up_kinds(w, s, acts[a].child, multiply(w, ours, s, &act, z->kinds), theirs, NULL, &act);
        else
            up_kinds(w, s, acts[a].child, ours, theirs, learns ? NULL : &act, &act);
    }
    finish(w, s, learns, kinds, acts, count, shares, theirs, last, values, worth, to);
    if (learns) learn_from(w, s, spot, shares, worth, ours, z->kinds);
    w->used = used;
}

/* A group of the turn or river holds hands with different pasts. What it learns should fit the
   ones that get there, so a hand counts in proportion to its reach. A little is left for the
   others, because a group that is never played would learn nothing. */
static void set_parts(Work *w, int s) {
    const Kinds *z = &w->kinds;
    const Start *start = &w->start[s];
    const Lanes *reach = start->reach[w->learner], *left = reach + z->tail;
    const Lanes least = same(w->job->least);
    Lanes *part = start->part, most = same(1e-30f);
    for (int k = 0; k < z->kinds; k++) most = larger(most, start->most[k] * left[k]);
    const Lanes scale = (1 - least) / most;
    for (int i = 0; i < z->kinds; i++) part[i] = least * z->number[i] + scale * reach[i];
    for (int i = z->kinds; i < z->tail; i++) part[i] = least * z->number[i] - scale * reach[i];
    for (int k = 0; k < z->kinds; k++)
        part[z->tail + k] = least * start->first[k] + scale * left[k] * start->both[k];
}

/* Puts the lanes of a street's last situations in the order of the next street's batch. */
static void collect(const Link *l, int more, Lanes *to, const Lanes *from, int size) {
    if (more) for (int i = 0; i < size; i++) to[i] += move(from[i], l->from, l->mask);
    else for (int i = 0; i < size; i++) to[i] = move(from[i], l->from, l->mask);
}
static const Lanes *reach_after(const Work *w, int s, const Link *l, int player) {
    const State *st = &w->states[s][l->spot];
    const Spot *spot = &w->job->street[s].spots[l->spot];
    return spot->player == player ? st->after[l->act - spot->act] : st->reach[player];
}

/* One batch of the river, number `kid` of those after the batch of the turn that is being played. */
static void play_river(Work *w, int number, int kid) {
    const Street *street = &w->job->street[RIVER];
    const Batch *batch = &street->batches[number];
    const Kinds *z = &w->kinds;
    const Start *start = &w->start[RIVER], *turn = &w->start[TURN];
    for (int n = 0; n < batch->link_count; n++) {
        const Link *l = &street->links[batch->links + n];
        for (int p = 0; p < 2; p++)
            collect(l, n, start->reach[p], reach_after(w, TURN, l, p), z->items);
        collect(l, n, start->first, turn->first, z->kinds);
        collect(l, n, start->most, turn->most, z->kinds);
        collect(l, n, start->both, turn->both, z->kinds);
    }
    set_parts(w, RIVER);
    const Target to = {.values = w->river_out[kid], .start = 1};
    up_kinds(w, RIVER, batch->root, start->reach[w->learner], start->reach[!w->learner], NULL, &to);
}

/* The turn and the river, for one batch of ways into the turn. `in` is how often each player gets there
   with each hand, and `out` gets what the learner's hands win. */
static void play_turn(Work *w, const Batch *batch, Lanes *const in[2], Lanes *out) {
    const Kinds *z = &w->kinds;
    const Start *start = &w->start[TURN];
    const Lanes *ours = in[w->learner], *theirs = in[!w->learner];
    for (int p = 0; p < 2; p++) {
        Lanes *reach = start->reach[p];
        memset(reach, 0, z->tail * sizeof(Lanes));
        for (int k = 0; k < z->kinds; k++) reach[z->tail + k] = same(1);
        for (int h = 0; h < HANDS; h++) {
            reach[z->kind_of[h]] += in[p][h];
            reach[z->items_of[h][0]] += in[p][h];
            reach[z->items_of[h][1]] += in[p][h];
        }
    }
    memcpy(start->first, start->reach[!w->learner], z->kinds * sizeof(Lanes));
    memset(start->most, 0, z->kinds * sizeof(Lanes));
    memset(start->both, 0, z->kinds * sizeof(Lanes));
    for (int h = 0; h < HANDS; h++) {
        const int k = z->kind_of[h];
        start->most[k] = larger(start->most[k], ours[h]);
        start->both[k] += ours[h] * theirs[h];
    }
    set_parts(w, TURN);
    down_turn(w, batch->root, start->reach[0], start->reach[1]);
    for (int k = 0; k < batch->kid_count; k++) play_river(w, batch->kids + k, k);
    Lanes *v = take_lanes(w, z->items);
    const Target to = {.values = v, .start = 1};
    up_kinds(w, TURN, batch->root, NULL, NULL, NULL, &to);
    for (int h = 0; h < HANDS; h++) {
        const int k = z->kind_of[h];
        out[h] = v[k] - v[z->items_of[h][0]] - v[z->items_of[h][1]] + theirs[h] * v[z->tail + k];
    }
}

#endif
