/* One board from before the flop to the end. */

#ifndef POKERBOT_TRAINER_PLAY_H
#define POKERBOT_TRAINER_PLAY_H

#include "flop.h"

/* Before the flop there is only one situation of each kind, and hands of one class play alike. So
   this part has plain numbers, and only the ends of the street lie side by side. */

/* Down through all situations: how often each class takes each action and gets to what follows. */
static void down_early(Work *w) {
    const Job *job = w->job;
    memset(w->in, 0, 2 * job->street[FLOP].batch_count * sizeof(Hands));
    for (int c = 0; c < CLASSES; c++) w->places[0].reach[0][c] = w->places[0].reach[1][c] = 1;
    for (int i = 0; i < job->early_count; i++) { /* what follows a situation comes after it */
        const Early *e = &job->early[i];
        Place *here = &w->places[i];
        if (e->place >= 0) {
            Hands *in = w->in + 2 * (e->place / LANES);
            for (int p = 0; p < 2; p++) {
                float *lane = (float *)in[p] + e->place % LANES;
                for (int h = 0; h < EVERY_HAND; h++)
                    lane[h * LANES] = here->reach[p][w->board.place[PREFLOP][h]];
            }
            continue;
        }
        const int me = e->player;
        const float *regrets = job->street[PREFLOP].regrets + e->first * CLASSES;
        for (int c = 0; c < CLASSES; c++) {
            float above[MOST_ACTIONS], sum = 0;
            for (int a = 0; a < e->count; a++) {
                const float regret = regrets[a * CLASSES + c];
                sum += above[a] = regret > 0 ? regret : 0;
            }
            for (int a = 0; a < e->count; a++) {
                Place *next = &w->places[e->child + a];
                here->shares[c][a] = sum > 0 ? above[a] / sum : 1.f / e->count;
                next->reach[me][c] = here->reach[me][c] * here->shares[c][a];
                next->reach[!me][c] = here->reach[!me][c];
            }
        }
    }
}

/* As `learn` in tables.h. `worth` is what each class won with each action. */
static void learn_early(const Work *w, const Early *e, const Place *here,
                        float worth[CLASSES][MOST_ACTIONS]) {
    const Job *job = w->job;
    const int32_t *class = w->board.place[PREFLOP];
    float *regrets = job->street[PREFLOP].regrets + e->first * CLASSES;
    float *played = job->street[PREFLOP].played + e->first * CLASSES;
    float own[CLASSES] = {0};
    for (int h = 0; h < HANDS; h++) own[class[h]] += here->reach[w->learner][class[h]];
    for (int c = 0; c < CLASSES; c++) {
        float mean = 0;
        for (int a = 0; a < e->count; a++) mean += here->shares[c][a] * worth[c][a];
        for (int a = 0; a < e->count; a++) {
            const float regret = regrets[a * CLASSES + c] + (worth[c][a] - mean);
            regrets[a * CLASSES + c] = regret > 0 ? regret : regret * (float)job->below;
            played[a * CLASSES + c] += w->weight[PREFLOP] * own[c] * here->shares[c][a];
        }
    }
}

/* Back up through all situations: what the learner wins with each hand, and learning. */
static void up_early(Work *w) {
    const Job *job = w->job;
    const int32_t *class = w->board.place[PREFLOP];
    for (int i = job->early_count - 1; i >= 0; i--) {
        const Early *e = &job->early[i];
        Place *here = &w->places[i];
        if (e->place >= 0) {
            const float *lane = (const float *)w->flop_out[e->place / LANES] + e->place % LANES;
            for (int h = 0; h < HANDS; h++) here->values[h] = lane[h * LANES];
            continue;
        }
        const int learns = e->player == w->learner;
        float worth[CLASSES][MOST_ACTIONS] = {{0}};
        memset(here->values, 0, sizeof here->values);
        for (int a = 0; a < e->count; a++) {
            const float *values = w->places[e->child + a].values;
            for (int h = 0; h < HANDS; h++) {
                worth[class[h]][a] += values[h];
                here->values[h] += learns ? here->shares[class[h]][a] * values[h] : values[h];
            }
        }
        if (learns) learn_early(w, e, here, worth);
    }
}

/* Plays the board of `w` out, and adds to `won` what the learner won. */
static void play_board(Work *w, double *won) {
    const Street *flop = &w->job->street[FLOP];
    const Board *b = &w->board;
    const int learner = w->learner;
    const int64_t used = w->used;
    down_early(w);
    for (int i = 0; i < flop->batch_count; i++) {
        const Batch *batch = &flop->batches[i];
        Lanes *in[2] = {w->in[2 * i], w->in[2 * i + 1]}, *out = w->flop_out[i];
        const Lanes *theirs = in[!learner];
        if (batch->root >= 0) play_flop(w, batch, in, out);
        if (batch->root == ALL_IN) showdown(b, batch->amounts[learner], theirs, out);
        if (batch->root == FOLDED) {
            Totals t;
            add_up(b, theirs, HANDS, &t);
            for (int h = 0; h < HANDS; h++)
                out[h] = batch->amounts[learner] * against(b, &t, theirs, h);
        } else
            remove_luck(w, PREFLOP, &w->luck[2 * i + learner], theirs, out);
        w->used = used;
    }
    up_early(w);
    for (int h = 0; h < HANDS; h++) won[learner] += w->places[0].values[h];
}

#endif
