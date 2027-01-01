/* The number-heavy part of all_hands.py, which explains the method and prepares the tables.

   Each round has one board and one "learner", the player whose hands all learn, in all of their
   betting situations. The other player only answers with the strategy so far, and learns next time.
   Situations of similar shape lie side by side in the lanes of the processor's wide registers. A
   "spot" is up to LANES situations, and an "act" is one action in each of them. Situations without
   that action are in the last lanes, and their numbers are 0 there.

   For each hand we need its "reach", the chance that its player's own actions lead here with it.
   For the learner's hands we also need their "values", what they win on average, summed over the
   hands of the opponent in proportion to their reach.

   This file holds the functions that Python calls. The steps of a round are in the folder
   `trainer`: types.h lists the numbers involved, boards.h and kinds.h prepare a board, play.h plays
   it out from before the flop, with flop.h and turn_and_river.h for the later streets, and tables.h
   learns. */

#include "trainer/boards.h"
#include "trainer/play.h"

static int64_t most_kids(const Job *job) {
    const Street *turn = &job->street[TURN];
    int64_t most = 0;
    for (int i = 0; i < turn->batch_count; i++)
        if (turn->batches[i].kid_count > most) most = turn->batches[i].kid_count;
    return most;
}

/* The memory that a thread needs. This counts every list of numbers at the size of the longest, and
   for each street all lists of the batch that has the most. */
EXPORT int64_t all_hands_room(const Job *job) {
    const Street *flop = &job->street[FLOP], *turn = &job->street[TURN];
    int64_t lists = most_kids(job) + 40;
    for (int s = FLOP; s < STREETS; s++) {
        const Street *street = &job->street[s];
        int64_t most = 0, here = 0;
        for (int i = 0; i < street->spot_count; i++) {
            if (i && street->spots[i].batch != street->spots[i - 1].batch) here = 0;
            here += 6 + 4 * street->spots[i].count;
            if (here > most) most = here;
        }
        lists += most;
    }
    return sizeof(Work) + lists * MOST_ITEMS * sizeof(Lanes) +
           (3 * flop->batch_count + turn->batch_count) * sizeof(Hands) +
           (flop->spot_count + turn->spot_count) * sizeof(State) + job->early_count * sizeof(Place);
}

static Work *set_up(const Job *job, Luck *luck, void *space) {
    Work *w = space;
    memset(w, 0, sizeof *w);
    w->job = job;
    w->luck = luck;
    w->space = space;
    w->used = (sizeof *w + 63) & ~(int64_t)63;
    w->places = take(w, job->early_count * sizeof(Place));
    w->in = take(w, 2 * job->street[FLOP].batch_count * sizeof(Hands));
    w->flop_out = take(w, job->street[FLOP].batch_count * sizeof(Hands));
    w->turn_out = take(w, job->street[TURN].batch_count * sizeof(Hands));
    for (int s = FLOP; s <= TURN; s++)
        w->states[s] = take(w, job->street[s].spot_count * sizeof(State));
    for (int s = TURN; s <= RIVER; s++) {
        Start *start = &w->start[s];
        for (int p = 0; p < 2; p++) start->reach[p] = take_lanes(w, MOST_ITEMS);
        start->part = take_lanes(w, MOST_ITEMS);
        start->first = take_lanes(w, HANDS);
        start->most = take_lanes(w, HANDS);
        start->both = take_lanes(w, HANDS);
    }
    w->river_out = take(w, most_kids(job) * sizeof(Lanes *));
    for (int i = 0; i < most_kids(job); i++) w->river_out[i] = take_lanes(w, MOST_ITEMS);
    return w;
}

/* Works on boards until all are done, together with other threads that share `next`. A board is a
   flop's number, two cards and the learner, and it has a weight for each street's averages. Each
   thread has its own `luck` and `space`. `won` gets what each player won while learning. */
EXPORT void all_hands_run(const Job *job, const int32_t *boards, const float *weights,
                          int64_t count, int64_t *next, Luck *luck, void *space, double *won) {
    const unsigned before = start_flushing();
    Work *w = set_up(job, luck, space);
    for (int64_t i; (i = __atomic_fetch_add(next, 1, __ATOMIC_RELAXED)) < count;) {
        const int32_t *board = boards + 4 * i;
        set_board(w, board[0], board[1], board[2]);
        w->learner = board[3];
        find_kinds(w);
        memcpy(w->weight, weights + STREETS * i, sizeof w->weight);
        play_board(w, won);
    }
    stop_flushing(before);
}

/* How often each hand on a flop ends in each step of strength, over all turns and rivers. */
EXPORT void all_hands_ends(const uint8_t *flop, uint16_t *ends) {
    int64_t order[HANDS];
    int32_t runs[HANDS], margin[HANDS];
    memset(ends, 0, FLOP_HANDS * BINS * sizeof *ends);
    for (int river = 1; river < 52; river++)
        for (int turn = 0; turn < river; turn++) {
            const uint8_t board[5] = {flop[0], flop[1], flop[2], turn, river};
            int twice = 0;
            for (int i = 0; i < 3; i++) twice |= flop[i] == turn || flop[i] == river;
            if (twice) continue;
            sort_hands(board, order);
            margins(order, runs, margin);
            for (int h = 0; h < HANDS; h++) {
                const int hand = hand_number(order[h] >> 8 & 255, order[h] & 255, flop, 3);
                ends[hand * BINS + step_of(margin[h])]++;
            }
        }
}

/* Lets one flop begin with what another has learned. Each group takes it from the hand that ends
   most alike, over all turns and rivers. Of the averages, only a part is `kept`. */
EXPORT void all_hands_copy(const Job *job, int from, int to, float kept) {
    const Street *flop = &job->street[FLOP];
    const int flops[2] = {from, to};
    const int32_t *group[2], *start[2];
    int32_t below[2][FLOP_HANDS][BINS]; /* how often a hand ends in each step or a weaker one */
    for (int i = 0; i < 2; i++) {
        const uint16_t *ends = job->ends + (int64_t)flops[i] * FLOP_HANDS * BINS;
        group[i] = job->flop_groups + (int64_t)flops[i] * FLOP_HANDS;
        start[i] = job->flop_starts + flops[i];
        for (int h = 0; h < FLOP_HANDS; h++)
            for (int bin = 0, sum = 0; bin < BINS; bin++)
                below[i][h][bin] = sum += ends[h * BINS + bin];
    }
    int32_t alike[FLOP_HANDS] = {0}; /* by group, plus one */
    for (int h = 0; h < FLOP_HANDS; h++) {
        const int mine = group[1][h] - start[1][0];
        if (alike[mine]) continue;
        int least = BINS * HANDS;
        for (int other = 0; other < FLOP_HANDS; other++) {
            int apart = 0;
            for (int bin = 0; bin < BINS; bin++)
                apart += abs(below[1][h][bin] - below[0][other][bin]);
            if (apart < least) least = apart, alike[mine] = group[0][other] - start[0][0] + 1;
        }
    }
    int64_t acts = 0;
    for (int i = 0; i < flop->spot_count; i++) acts += flop->spots[i].count;
    for (int a = 0; a < acts; a++) {
        const int64_t width = flop->acts[a].width;
        int64_t row[2]; /* the first of each flop */
        for (int i = 0; i < 2; i++)
            row[i] = start[i][0] * flop->width + flop->acts[a].first * (start[i][1] - start[i][0]);
        for (int g = 0; g < start[1][1] - start[1][0]; g++) {
            const int64_t there = row[0] + (alike[g] - 1) * width, here = row[1] + g * width;
            for (int lane = 0; lane < width; lane++) {
                if (from != to) flop->regrets[here + lane] = flop->regrets[there + lane];
                flop->played[here + lane] = kept * flop->played[there + lane];
            }
        }
    }
}

/* Number the margins, plus MAX_MARGIN, that come up on these boards, in the order of the hands
   there. `groups` has a place for each, with -1 so far. Returns how many have a number by now. */
EXPORT int64_t all_hands_number(const uint8_t *boards, int64_t count, int64_t known,
                                int32_t *groups) {
    int64_t order[HANDS];
    int32_t runs[HANDS], margin[HANDS], by_number[HANDS];
    for (const uint8_t *board = boards; board < boards + 5 * count; board += 5) {
        sort_hands(board, order);
        margins(order, runs, margin);
        for (int h = 0; h < HANDS; h++)
            by_number[hand_number(order[h] >> 8 & 255, order[h] & 255, board, 5)] = margin[h];
        for (int h = 0; h < HANDS; h++) {
            int32_t *group = &groups[by_number[h] + MAX_MARGIN];
            if (*group < 0) *group = known++;
        }
    }
    return known;
}

EXPORT int64_t all_hands_job_size(void) { return sizeof(Job); }
