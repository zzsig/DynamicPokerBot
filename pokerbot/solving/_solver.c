/* The number-heavy part of solver.py, which explains the method and prepares the tables.

   Hands are the columns of every table. _betting.h explains `reach` and `values`. */

#include "_betting.h"

#define LANES 8 /* how many finished situations are worked out side by side */

/* Everything about one situation. The first part must match `_Problem` in solver.py. */
typedef struct {
    const Row *table;
    const int64_t *starts; /* first row of each street; street 0 is the one to solve */
    int64_t streets;
    const float *ranges; /* two rows, one per seat */
    int64_t hands, slots; /* columns of each table, and rows of `regrets` */
    const int64_t *cards; /* two per hand */
    const int64_t *ends;  /* river: where each run of equal hands ends, from weak to strong */
    int64_t end_count;
    const float *equity; /* turn: average result of each hand against each other one */
    float *regrets, *sums;
    const int64_t *locks; /* for each row of street 0, its first row in `locked`, or -1 */
    const float *locked;
    /* The habits of a player, blended into what they learn: how much of their play follows the
       habits at each row of `table`, and the habits themselves, laid out like the sums. These may
       be missing. */
    const float *habit_shares, *habits, *river_habits;
    /* Only used on the turn. */
    int64_t river_cards, river_hands, river_slots;
    const int64_t *river_index; /* for each river card, the hands left, from weak to strong */
    const int64_t *river_ends, *river_end_counts;
    int64_t river_end_width;
    float *river_regrets, *river_sums; /* `river_sums` may be missing */
    /* Working space. */
    int64_t most_rows, most_moves; /* on any street, and in any situation */
    int64_t *where, *river_hand_cards;
    float *reach, *values, *river_reach, *river_values, *shares;
} Problem;

/* The cards and results needed to value a finished situation on one street. */
typedef struct {
    int64_t hands;
    const int64_t *cards, *ends;
    int64_t end_count;
    const float *equity;
} Cards;

/* GCC and Clang turn these into whichever wide registers the processor has. */
typedef float Lanes __attribute__((vector_size(LANES * sizeof(float))));

/* On the turn: every hand against every other one, by the table of average results. */
static void average_showdown(const Cards *c, const Lanes *restrict chance, Lanes *restrict result) {
    const int64_t n = c->hands;
    for (int64_t h = 0; h < n; h++) {
        const float *row = c->equity + h * n;
        Lanes total = {0};
        for (int64_t other = 0; other < n; other++) total += row[other] * chance[other];
        result[h] = total;
    }
}

/* A fold, or a showdown with all cards on the table. Players cannot hold the same card, so hands
   that share one are left out by keeping sums for each card. */
static void fold_or_showdown(const Cards *c, int showdown, const Lanes *restrict chance,
                             Lanes *restrict result) {
    const int64_t n = c->hands, *cards = c->cards;
    Lanes all = {0}, by_card[52] = {{0}};
    for (int64_t h = 0; h < n; h++) {
        all += chance[h];
        by_card[cards[2 * h]] += chance[h];
        by_card[cards[2 * h + 1]] += chance[h];
    }
    for (int64_t h = 0; h < n; h++)
        result[h] = all - by_card[cards[2 * h]] - by_card[cards[2 * h + 1]];
    if (!showdown) { /* the hand itself was taken out twice */
        for (int64_t h = 0; h < n; h++) result[h] += chance[h];
        return;
    }
    /* Hands below, plus hands below or equal, minus all hands. */
    Lanes below = {0}, below_by_card[52] = {{0}};
    int64_t start = 0;
    for (int64_t e = 0; e < c->end_count; e++) {
        const int64_t end = c->ends[e];
        for (int64_t h = start; h < end; h++)
            result[h] = below - below_by_card[cards[2 * h]] - below_by_card[cards[2 * h + 1]] -
                        result[h];
        for (int64_t h = start; h < end; h++) {
            below += chance[h];
            below_by_card[cards[2 * h]] += chance[h];
            below_by_card[cards[2 * h + 1]] += chance[h];
        }
        for (int64_t h = start; h < end; h++)
            result[h] += below - below_by_card[cards[2 * h]] - below_by_card[cards[2 * h + 1]];
        start = end;
    }
}

/* Values of up to LANES finished situations of one kind. */
static void end_values(const Cards *c, int showdown, const float *const *reach,
                       const float *amounts, float *const *out, int count, Lanes *restrict chance,
                       Lanes *restrict result) {
    const int64_t n = c->hands;
    memset(chance, 0, n * sizeof(Lanes));
    for (int k = 0; k < count; k++)
        for (int64_t h = 0; h < n; h++) chance[h][k] = reach[k][h];
    if (showdown && c->equity) average_showdown(c, chance, result);
    else fold_or_showdown(c, showdown, chance, result);
    for (int k = 0; k < count; k++)
        for (int64_t h = 0; h < n; h++) out[k][h] = amounts[k] * result[h][k];
}

static void finished_values(const Street *s, const Cards *cards, int64_t kind, Lanes *space) {
    const int64_t n = cards->hands;
    const float *reach[LANES];
    float amounts[LANES], *out[LANES];
    int count = 0;
    for (int64_t i = 0; i < s->count; i++) {
        const Row *row = s->rows + i;
        if (row->kind == kind) {
            reach[count] = s->reach + s->where[i] * n;
            out[count] = s->values + i * n;
            amounts[count++] = kind == FOLDED ? fold_amount(row, s->me) : (float)row->amount;
        }
        if (count == LANES || (count && i == s->count - 1)) {
            end_values(cards, kind == SHOWDOWN, reach, amounts, out, count, space, space + n);
            count = 0;
        }
    }
}

/* Values for a street. The rows of `values` where the river comes must already be filled in. */
static void finish_street(const Street *s, const Cards *cards, Lanes *space) {
    finished_values(s, cards, FOLDED, space);
    finished_values(s, cards, SHOWDOWN, space);
    go_up(s, cards->hands);
}

/* Play out the river betting on street `number` after one river card, and add `scale` times what
   each hand of the turn wins to `out`. `before` has the other player's chances on the turn. */
static void play_river(const Problem *p, int me, int mode, int64_t card, int64_t number,
                       const float *before, float scale, float *out, Lanes *space) {
    const int64_t m = p->river_hands, offset = card * p->river_slots * m;
    const int64_t first = p->starts[number], count = p->starts[number + 1] - first;
    const int64_t *index = p->river_index + card * m;
    const Cards cards = {m, p->river_hand_cards + 2 * card * m,
                         p->river_ends + card * p->river_end_width, p->river_end_counts[card],
                         NULL};
    const Street river = {p->table + first, count, me, mode, p->river_reach, p->river_values,
                          p->river_regrets + offset,
                          p->river_sums ? p->river_sums + offset : NULL, p->shares,
                          p->where + p->starts[1], NULL, NULL, p->habit_shares + first,
                          p->river_habits ? p->river_habits + offset : NULL};
    for (int64_t h = 0; h < m; h++) p->river_reach[h] = before[index[h]];
    go_down(&river, m);
    finish_street(&river, &cards, space);
    for (int64_t h = 0; h < m; h++) out[index[h]] += scale * p->river_values[h];
}

/* The value of each hand of player `me` in the whole situation, over the `picked` river cards. */
static void one_side(const Problem *p, int me, int mode, const int64_t *picked,
                     int64_t picked_count, Lanes *space) {
    const int64_t n = p->hands;
    const Cards cards = {n, p->cards, p->ends, p->end_count, p->equity};
    const Street now = {p->table, p->starts[1], me, mode, p->reach, p->values, p->regrets, p->sums,
                        p->shares, p->where, p->locks, p->locked, p->habit_shares, p->habits};
    memcpy(p->reach, p->ranges + (1 - me) * n, n * sizeof(float));
    go_down(&now, n);
    /* Every pair of hands sees 44 of the 48 river cards. */
    const float scale = p->streets > 1 ? (float)p->river_cards / picked_count / 44 : 0;
    for (int64_t i = 0; i < now.count; i++) {
        if (now.rows[i].kind != CARD_COMES) continue;
        float *out = p->values + i * n;
        memset(out, 0, n * sizeof(float));
        for (int64_t k = 0; k < picked_count; k++)
            play_river(p, me, mode, picked[k], now.rows[i].child, p->reach + p->where[i] * n,
                       scale, out, space);
    }
    finish_street(&now, &cards, space);
}

/* Memory that begins where the widest registers read it fastest. */
static void *room(size_t bytes) { return aligned_alloc(64, (bytes / 64 + 1) * 64); }

static int make_space(Problem *p, Lanes **space) {
    const int64_t n = p->hands, rows = p->most_rows, m = p->river_hands;
    p->where = room((p->starts[1] + rows) * sizeof(int64_t));
    p->reach = room((p->starts[1] + 1) * n * sizeof(float));
    p->values = room(p->starts[1] * n * sizeof(float));
    p->river_reach = room((rows + 1) * (m + 1) * sizeof(float));
    p->river_values = room((rows + 1) * (m + 1) * sizeof(float));
    p->shares = room((p->most_moves + 1) * n * sizeof(float));
    p->river_hand_cards = room((2 * p->river_cards * m + 1) * sizeof(int64_t));
    *space = room(2 * n * sizeof(Lanes));
    if (!p->where || !p->reach || !p->values || !p->river_reach || !p->river_values ||
        !p->shares || !p->river_hand_cards || !*space)
        return 0;
    for (int64_t k = 0; k < p->river_cards * m; k++)
        for (int side = 0; side < 2; side++)
            p->river_hand_cards[2 * k + side] = p->cards[2 * p->river_index[k] + side];
    return 1;
}

static void free_space(Problem *p, Lanes *space) {
    free(p->where); free(p->reach); free(p->values); free(p->river_reach); free(p->river_values);
    free(p->shares); free(p->river_hand_cards); free(space);
}

/* Learn for some rounds, with `cards_per_round` river cards in each, in the given order.
   Returns 0, or -1 if there was not enough memory. */
EXPORT int solver_learn(const Problem *given, int64_t rounds, int64_t cards_per_round,
                        const int64_t *order) {
    Problem p = *given;
    Lanes *space = NULL;
    int64_t *visits = calloc(p.river_cards + 1, sizeof(int64_t));
    int64_t *picked = malloc((cards_per_round + 1) * sizeof(int64_t));
    const int ready = make_space(&p, &space) && visits && picked;
    if (ready) {
        const unsigned before = start_flushing();
        const int64_t river_size = p.river_slots * p.river_hands;
        int64_t position = 0;
        for (int64_t round = 0; round < rounds; round++) {
            discount(p.regrets, p.sums, p.slots * p.hands, round);
            for (int64_t k = 0; k < cards_per_round; k++) {
                const int64_t card = picked[k] = order[position];
                position = (position + 1) % p.river_cards;
                discount(p.river_regrets + card * river_size,
                         p.river_sums ? p.river_sums + card * river_size : NULL, river_size,
                         visits[card]++);
            }
            for (int me = 0; me < 2; me++) one_side(&p, me, LEARN, picked, cards_per_round, space);
        }
        stop_flushing(before);
    }
    free_space(&p, space);
    free(visits);
    free(picked);
    return ready ? 0 : -1;
}

/* Each hand's value for `me` against the average strategy: with the best reply, or with the
   average strategy as well. */
EXPORT int solver_values(const Problem *given, int me, int best, const int64_t *order,
                         float *out) {
    Problem p = *given;
    Lanes *space = NULL;
    const int ready = make_space(&p, &space);
    if (ready) {
        const unsigned before = start_flushing();
        one_side(&p, me, best ? BEST : AVERAGE, order, p.river_cards, space);
        memcpy(out, p.values, p.hands * sizeof(float));
        stop_flushing(before);
    }
    free_space(&p, space);
    return ready ? 0 : -1;
}

/* Lets solver.py check that it was written for this version of the file. */
EXPORT int64_t solver_problem_size(void) { return sizeof(Problem); }

/* The average result of each hand against each other one, over all river cards. */
EXPORT void solver_equity(const int64_t *cards, int64_t hands, const int64_t *river_index,
                          const int64_t *river_ends, const int64_t *river_end_counts,
                          int64_t river_cards, int64_t river_hands, int64_t river_end_width,
                          float *equity) {
    memset(equity, 0, hands * hands * sizeof(float));
    for (int64_t card = 0; card < river_cards; card++) {
        const int64_t *index = river_index + card * river_hands;
        int64_t start = 0;
        for (int64_t e = 0; e < river_end_counts[card]; e++) {
            const int64_t end = river_ends[card * river_end_width + e];
            for (int64_t i = start; i < end; i++) {
                float *row = equity + index[i] * hands;
                for (int64_t j = 0; j < start; j++) row[index[j]] += 1.0f / 44;
                for (int64_t j = end; j < river_hands; j++) row[index[j]] -= 1.0f / 44;
            }
            start = end;
        }
    }
    /* Both players can't hold the same card. */
    for (int64_t i = 0; i < hands; i++)
        for (int64_t j = 0; j < hands; j++) {
            const int64_t *a = cards + 2 * i, *b = cards + 2 * j;
            if (a[0] == b[0] || a[0] == b[1] || a[1] == b[0] || a[1] == b[1])
                equity[i * hands + j] = 0;
        }
}
