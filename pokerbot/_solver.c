/* The number-heavy part of solver.py, which explains the method and prepares the tables.

   Hands are the columns of every table. `reach` is how likely the other player is to hold each
   hand and to have played this way with it. `values` is what the walking player wins with each
   hand, weighted by the chance that the other player gets here. */

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef __SSE__
#include <xmmintrin.h>
#define CAN_FLUSH 1
#endif
#define EXPORT __attribute__((visibility("default")))

enum { ACTS, FOLDED, SHOWDOWN, RIVER_COMES };
enum { LEARN, BEST, AVERAGE };
#define LANES 8 /* how many finished situations are worked out side by side */

typedef struct { int64_t kind, player, child, count, slot, amount; } Row;

/* Everything about one situation. The first part must match `_Problem` in solver.py. */
typedef struct {
    const Row *table;
    const int64_t *starts; /* first row of each street; street 0 is the one to solve */
    int64_t streets;
    const float *ranges; /* two rows, one per seat */
    int64_t hands;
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
    int64_t most_rows, most_moves;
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

/* Values of up to LANES finished situations. Players cannot hold the same card, so hands that
   share one are left out by keeping sums for each card. */
static void end_values(const Cards *c, int compare, const float *const *reach,
                       const float *amounts, float *const *out, int count, Lanes *restrict chance,
                       Lanes *restrict result) {
    const int64_t n = c->hands;
    memset(chance, 0, n * sizeof(Lanes));
    for (int k = 0; k < count; k++)
        for (int64_t h = 0; h < n; h++) chance[h][k] = reach[k][h];
    if (compare && c->equity) {
        for (int64_t h = 0; h < n; h++) {
            const float *row = c->equity + h * n;
            Lanes total = {0};
            for (int64_t other = 0; other < n; other++) total += row[other] * chance[other];
            result[h] = total;
        }
    } else {
        Lanes all = {0}, by_card[52] = {{0}};
        for (int64_t h = 0; h < n; h++) {
            all += chance[h];
            by_card[c->cards[2 * h]] += chance[h];
            by_card[c->cards[2 * h + 1]] += chance[h];
        }
        for (int64_t h = 0; h < n; h++)
            result[h] = all - by_card[c->cards[2 * h]] - by_card[c->cards[2 * h + 1]];
        if (!compare) {
            for (int64_t h = 0; h < n; h++) result[h] += chance[h];
        } else { /* hands below, plus hands below or equal, minus all hands */
            Lanes below = {0}, below_by_card[52] = {{0}};
            int64_t start = 0;
            for (int64_t e = 0; e < c->end_count; e++) {
                const int64_t end = c->ends[e];
                for (int64_t h = start; h < end; h++)
                    result[h] = below - below_by_card[c->cards[2 * h]] -
                                below_by_card[c->cards[2 * h + 1]] - result[h];
                for (int64_t h = start; h < end; h++) {
                    below += chance[h];
                    below_by_card[c->cards[2 * h]] += chance[h];
                    below_by_card[c->cards[2 * h + 1]] += chance[h];
                }
                for (int64_t h = start; h < end; h++)
                    result[h] += below - below_by_card[c->cards[2 * h]] -
                                 below_by_card[c->cards[2 * h + 1]];
                start = end;
            }
        }
    }
    for (int k = 0; k < count; k++)
        for (int64_t h = 0; h < n; h++) out[k][h] = amounts[k] * result[h][k];
}

/* Turn each hand's positive weights into probabilities, or equal ones if there are none. */
static void to_shares(const float *restrict weights, int64_t moves, int64_t n,
                      float *restrict out) {
    float *restrict total = out + moves * n; /* one spare row */
    memset(total, 0, n * sizeof(float));
    for (int64_t a = 0; a < moves; a++)
        for (int64_t h = 0; h < n; h++) {
            const float w = weights[a * n + h];
            total[h] += w > 0 ? w : 0;
        }
    const float equal = 1.0f / moves;
    for (int64_t a = 0; a < moves; a++)
        for (int64_t h = 0; h < n; h++) {
            const float w = weights[a * n + h];
            const float share = (w > 0 ? w : 0) / (total[h] > 0 ? total[h] : 1);
            out[a * n + h] = total[h] > 0 ? share : equal;
        }
}

/* One street of the walk. */
typedef struct {
    const Problem *p;
    int64_t start, end;
    int me, mode;
    Cards cards;
    float *reach, *values, *regrets, *sums;
    const float *habits;
    int use_locks;
    Lanes *chance, *result;
} Street;

/* How much of the play at row `i` follows habits. The sums already include them. */
static float habit_share(const Street *s, int64_t i) {
    return s->mode == LEARN && s->habits ? s->p->habit_shares[i] : 0;
}

/* The strategy at row `i`, without any habits. */
static const float *shares_at(const Street *s, int64_t i, const Row *row) {
    const Problem *p = s->p;
    if (s->use_locks && p->locks[i] >= 0) return p->locked + p->locks[i] * s->cards.hands;
    to_shares((s->mode == LEARN ? s->regrets : s->sums) + row->slot * s->cards.hands, row->count,
              s->cards.hands, p->shares);
    return p->shares;
}

/* How likely the other player is to get to each situation. `reach` starts with one row, and
   `where` says which row belongs to each situation. */
static void go_down(const Street *s) {
    const Problem *p = s->p;
    const int64_t n = s->cards.hands;
    int64_t used = 1;
    p->where[s->start] = 0;
    for (int64_t i = s->start; i < s->end; i++) {
        const Row *row = p->table + i;
        if (row->kind != ACTS) continue;
        if (row->player == s->me) {
            for (int64_t a = 0; a < row->count; a++) p->where[row->child + a] = p->where[i];
            continue;
        }
        const float *restrict shares = shares_at(s, i, row);
        const float *restrict before = s->reach + p->where[i] * n;
        const float habit = habit_share(s, i);
        const float *restrict habits = habit > 0 ? s->habits + row->slot * n : shares;
        for (int64_t a = 0; a < row->count; a++) {
            float *restrict after = s->reach + used * n;
            for (int64_t h = 0; h < n; h++)
                after[h] = before[h] * ((1 - habit) * shares[a * n + h] + habit * habits[a * n + h]);
            if (s->mode == LEARN && s->sums) {
                float *restrict sum = s->sums + (row->slot + a) * n;
                for (int64_t h = 0; h < n; h++) sum[h] += after[h];
            }
            p->where[row->child + a] = used++;
        }
    }
}

static void finished_values(const Street *s, int64_t kind) {
    const Problem *p = s->p;
    const int64_t n = s->cards.hands;
    const float *reach[LANES];
    float amounts[LANES], *out[LANES];
    int count = 0;
    for (int64_t i = s->start; i < s->end; i++) {
        const Row *row = p->table + i;
        if (row->kind == kind) {
            reach[count] = s->reach + p->where[i] * n;
            out[count] = s->values + (i - s->start) * n;
            amounts[count++] =
                (float)(kind == FOLDED && row->player == s->me ? -row->amount : row->amount);
        }
        if (count == LANES || (count && i == s->end - 1)) {
            end_values(&s->cards, kind == SHOWDOWN, reach, amounts, out, count, s->chance,
                       s->result);
            count = 0;
        }
    }
}

/* The walking player's values, learning from them if asked to. The rows of `values` where the
   river comes must already be filled in. */
static void go_up(const Street *s) {
    const Problem *p = s->p;
    const int64_t n = s->cards.hands;
    finished_values(s, FOLDED);
    finished_values(s, SHOWDOWN);
    for (int64_t i = s->end - 1; i >= s->start; i--) {
        const Row *row = p->table + i;
        if (row->kind != ACTS) continue;
        float *restrict out = s->values + (i - s->start) * n;
        const float *restrict below = s->values + (row->child - s->start) * n;
        const int locked = s->use_locks && p->locks[i] >= 0;
        if (row->player != s->me || (s->mode == BEST && !locked)) {
            const int add = row->player != s->me;
            memcpy(out, below, n * sizeof(float));
            for (int64_t a = 1; a < row->count; a++)
                for (int64_t h = 0; h < n; h++) {
                    const float value = below[a * n + h];
                    out[h] = add ? out[h] + value : (out[h] > value ? out[h] : value);
                }
            continue;
        }
        const float *restrict shares = shares_at(s, i, row);
        memset(out, 0, n * sizeof(float));
        for (int64_t a = 0; a < row->count; a++)
            for (int64_t h = 0; h < n; h++) out[h] += shares[a * n + h] * below[a * n + h];
        if (s->mode != LEARN || locked) continue;
        /* The free part of the player learns as if it were all of them. */
        float *restrict regrets = s->regrets + row->slot * n;
        for (int64_t a = 0; a < row->count; a++)
            for (int64_t h = 0; h < n; h++) regrets[a * n + h] += below[a * n + h] - out[h];
        const float habit = habit_share(s, i);
        if (habit <= 0) continue;
        const float *restrict habits = s->habits + row->slot * n;
        for (int64_t h = 0; h < n; h++) out[h] *= 1 - habit;
        for (int64_t a = 0; a < row->count; a++)
            for (int64_t h = 0; h < n; h++)
                out[h] += habit * habits[a * n + h] * below[a * n + h];
    }
}

/* The value of each hand of player `me` in the whole situation, over the `picked` river cards. */
static void one_side(const Problem *p, int me, int mode, const int64_t *picked,
                     int64_t picked_count, Lanes *space) {
    const int64_t n = p->hands, m = p->river_hands;
    const Cards cards = {n, p->cards, p->ends, p->end_count, p->equity};
    const Street now = {p,         0,         p->starts[1], me, mode,  cards,
                        p->reach,  p->values, p->regrets,   p->sums, p->habits, 1, space,
                        space + n};
    memcpy(p->reach, p->ranges + (1 - me) * n, n * sizeof(float));
    go_down(&now);
    /* Every pair of hands sees 44 of the 48 river cards. */
    const float scale = p->streets > 1 ? (float)p->river_cards / picked_count / 44 : 0;
    for (int64_t i = 0; i < p->starts[1]; i++) {
        if (p->table[i].kind != RIVER_COMES) continue;
        const float *before = p->reach + p->where[i] * n;
        float *out = p->values + i * n;
        const int64_t street = p->table[i].child;
        memset(out, 0, n * sizeof(float));
        for (int64_t k = 0; k < picked_count; k++) {
            const int64_t card = picked[k], offset = card * p->river_slots * m;
            const int64_t *index = p->river_index + card * m;
            const Cards river_cards = {m, p->river_hand_cards + 2 * card * m,
                                       p->river_ends + card * p->river_end_width,
                                       p->river_end_counts[card], NULL};
            const Street river = {p, p->starts[street], p->starts[street + 1], me, mode,
                                  river_cards, p->river_reach, p->river_values,
                                  p->river_regrets + offset,
                                  p->river_sums ? p->river_sums + offset : NULL,
                                  p->river_habits ? p->river_habits + offset : NULL, 0, space,
                                  space + n};
            for (int64_t h = 0; h < m; h++) p->river_reach[h] = before[index[h]];
            go_down(&river);
            go_up(&river);
            for (int64_t h = 0; h < m; h++) out[index[h]] += scale * p->river_values[h];
        }
    }
    go_up(&now);
}

/* Let early rounds, which were played badly, count for less. */
static void discount(float *restrict regrets, float *restrict sums, int64_t size, int64_t visit) {
    const double power = pow((double)visit, 1.5);
    const float gain = (float)(power / (power + 1));
    const float share = (float)pow((double)visit / (visit + 1), 2);
    for (int64_t i = 0; i < size; i++) regrets[i] *= regrets[i] > 0 ? gain : 0.5f;
    if (sums)
        for (int64_t i = 0; i < size; i++) sums[i] *= share;
}

static int make_space(Problem *p, Lanes **space) {
    const int64_t n = p->hands, rows = p->most_rows, m = p->river_hands;
    p->where = malloc(p->starts[p->streets] * sizeof(int64_t));
    p->reach = malloc((p->starts[1] + 1) * n * sizeof(float));
    p->values = malloc(p->starts[1] * n * sizeof(float));
    p->river_reach = malloc((rows + 1) * (m + 1) * sizeof(float));
    p->river_values = malloc((rows + 1) * (m + 1) * sizeof(float));
    p->shares = malloc((p->most_moves + 1) * n * sizeof(float));
    p->river_hand_cards = malloc((2 * p->river_cards * m + 1) * sizeof(int64_t));
    *space = aligned_alloc(sizeof(Lanes), 2 * n * sizeof(Lanes));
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

/* Numbers too small to matter are slow to work with, so treat them as zero in here. */
static unsigned start_flushing(void) {
#ifdef CAN_FLUSH
    const unsigned before = _mm_getcsr();
    _mm_setcsr(before | 0x8040);
    return before;
#else
    return 0;
#endif
}

static void stop_flushing(unsigned before) {
#ifdef CAN_FLUSH
    _mm_setcsr(before);
#else
    (void)before;
#endif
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
        const Row *last = p.table + p.starts[1] - 1;
        int64_t slots = 0, position = 0;
        for (const Row *row = p.table; row <= last; row++) slots += row->count;
        const int64_t river_size = p.river_slots * p.river_hands;
        for (int64_t round = 0; round < rounds; round++) {
            if (round) discount(p.regrets, p.sums, slots * p.hands, round);
            for (int64_t k = 0; k < cards_per_round; k++) {
                const int64_t card = picked[k] = order[position];
                position = (position + 1) % p.river_cards;
                if (visits[card])
                    discount(p.river_regrets + card * river_size,
                             p.river_sums ? p.river_sums + card * river_size : NULL, river_size,
                             visits[card]);
                visits[card]++;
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

/* For each hand, the total chance of the other player's hands that share no card with it. */
EXPORT void solver_compatible(const int64_t *cards, const float *range, int64_t hands,
                              double *out) {
    double all = 0, by_card[52] = {0};
    for (int64_t h = 0; h < hands; h++) {
        all += range[h];
        by_card[cards[2 * h]] += range[h];
        by_card[cards[2 * h + 1]] += range[h];
    }
    for (int64_t h = 0; h < hands; h++)
        out[h] = all - by_card[cards[2 * h]] - by_card[cards[2 * h + 1]] + range[h];
}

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
    for (int64_t i = 0; i < hands; i++)
        for (int64_t j = 0; j < hands; j++) {
            const int64_t *a = cards + 2 * i, *b = cards + 2 * j;
            if (a[0] == b[0] || a[0] == b[1] || a[1] == b[0] || a[1] == b[1])
                equity[i * hands + j] = 0;
        }
}

/* Python only needs this to accept the file as a module. solver.py calls the functions above. */
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_solver", NULL, -1, NULL,
                                    NULL, NULL, NULL, NULL};

PyMODINIT_FUNC PyInit__solver(void) { return PyModule_Create(&module); }
