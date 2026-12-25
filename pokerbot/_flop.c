/* The number-heavy part of flop.py, which explains the method and prepares the tables.

   Every table has one column per hand, for the hands possible on the flop. Hands that a later card
   makes impossible stay in the tables with a chance of zero. `reach` is how likely the other
   player is to hold each hand and to have played this way with it. `values` is what the walking
   player wins with each hand, weighted by the chance that the other player gets here.

   On the river, hands are put into groups by strength, and the betting is played out by groups.
   Many endings of the turn have the same river betting apart from the amounts, so LANES of them
   are worked out side by side, as one block. */

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef __SSE__
#include <xmmintrin.h>
#define CAN_FLUSH 1
#endif
#include "_hand_value.h"
#define EXPORT __attribute__((visibility("default")))
#define INLINE static inline __attribute__((always_inline))

enum { ACTS, FOLDED, SHOWDOWN, CARD_COMES }; /* the turn uses SHOWDOWN like CARD_COMES */
enum { LEARN, BEST, AVERAGE };
#ifdef __AVX512F__
#define LANES 16
#else
#define LANES 8
#endif
#define GROUPS 64          /* the last one is for hands that the river card makes impossible */
#define WIDE (GROUPS * LANES)
#define LEFT 49            /* cards that can come on the turn */

typedef float Lanes __attribute__((vector_size(LANES * sizeof(float))));

/* `child` is the first situation after this one. Where a card comes it is the number of the betting
   after it: on the flop the turn's, and on the turn `block * LANES + lane` for the river. After an
   all in, the later bettings are nothing but the showdown. */
typedef struct { int64_t kind, player, child, count, slot, amount; } Row;

/* Must match `_Problem` in flop.py. */
typedef struct {
    int64_t hands, threads;
    const int64_t *cards;   /* two per hand */
    const float *ranges;    /* two rows, one per seat */
    const float *alive;     /* for each turn card, 1 for the hands still possible */
    const uint8_t *groups;  /* for each turn and river card, the group of each hand */
    const uint8_t *kinds;   /* for each turn and river card, which rivers are played alike */
    int64_t kind_count;
    const Row *flop;
    int64_t flop_rows, flop_slots;
    const int64_t *locks;   /* for each flop row, its first row in `locked`, or -1 */
    const float *locked;
    const Row *turn;        /* all turn bettings, one after the other */
    const int64_t *turn_starts;
    int64_t turns, turn_slots;
    const Row *river;       /* one betting per block; amounts are in `river_amounts` */
    const int64_t *river_starts;
    const float *river_amounts; /* LANES per river row */
    int64_t blocks, river_slots;
    /* The habits of a player, blended into what they learn on the flop and the turn: how much of
       their play follows the habits at each row, and the habits themselves, laid out like the
       sums. These may be missing. */
    const float *habit_shares, *habits, *turn_habit_shares, *turn_habits;
    float *regrets, *sums, *turn_regrets, *turn_sums, *river_regrets, *river_sums;
    /* `turn_sums` and `river_sums` may be missing. */
} Problem;

/* Working space of one thread. */
typedef struct {
    int64_t *where, *river_where;
    float *reach, *values, *river_reach, *river_values, *shares;
    int64_t blocks; /* of rivers, and then of folds on the turn */
    float **rows;   /* where the row of each lane is */
    Lanes *chance, *values_in_lanes, *total;
} Space;

/* Turn each column's positive weights into probabilities, or equal ones if there are none. */
INLINE void to_shares(const float *restrict weights, int64_t moves, int64_t n,
                      float *restrict out) {
    float *restrict scale = out + moves * n; /* one spare row */
    for (int64_t h = 0; h < n; h++) scale[h] = 0;
    for (int64_t a = 0; a < moves; a++)
        for (int64_t h = 0; h < n; h++)
            scale[h] += weights[a * n + h] > 0 ? weights[a * n + h] : 0;
    for (int64_t h = 0; h < n; h++) scale[h] = scale[h] > 0 ? 1 / scale[h] : 0;
    const float equal = 1.0f / moves;
    for (int64_t a = 0; a < moves; a++)
        for (int64_t h = 0; h < n; h++) {
            const float w = weights[a * n + h] > 0 ? weights[a * n + h] : 0;
            out[a * n + h] = scale[h] > 0 ? w * scale[h] : equal;
        }
}

/* The betting on one street, walked for player `me`. */
typedef struct {
    const Row *rows;
    int64_t count;
    int me, mode;
    float *reach, *values, *regrets, *sums, *shares;
    int64_t *where;
    const int64_t *locks;
    const float *locked;
    const float *habit_shares, *habits;
} Street;

/* How much of the play at row `i` follows habits. The sums already include them. */
INLINE float habit_share(const Street *s, int64_t i) {
    return s->mode == LEARN && s->habits ? s->habit_shares[i] : 0;
}

INLINE const float *shares_at(const Street *s, int64_t i, int64_t n) {
    if (s->locks && s->locks[i] >= 0) return s->locked + s->locks[i] * n;
    to_shares((s->mode == LEARN ? s->regrets : s->sums) + s->rows[i].slot * n, s->rows[i].count, n,
              s->shares);
    return s->shares;
}

/* How likely the other player is to get to each situation. `reach` starts with one row, and
   `where` says which row belongs to each situation. */
INLINE void go_down(const Street *s, int64_t n) {
    int64_t used = 1;
    s->where[0] = 0;
    for (int64_t i = 0; i < s->count; i++) {
        const Row *row = s->rows + i;
        if (row->kind != ACTS) continue;
        if (row->player == s->me) {
            for (int64_t a = 0; a < row->count; a++) s->where[row->child + a] = s->where[i];
            continue;
        }
        const float *restrict shares = shares_at(s, i, n);
        const float *restrict before = s->reach + s->where[i] * n;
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
            s->where[row->child + a] = used++;
        }
    }
}

/* The walking player's values, learning from them if asked to. The rows of `values` where the
   betting ends must already be filled in. */
INLINE void go_up(const Street *s, int64_t n) {
    for (int64_t i = s->count - 1; i >= 0; i--) {
        const Row *row = s->rows + i;
        if (row->kind != ACTS) continue;
        float *restrict out = s->values + i * n;
        const float *restrict below = s->values + row->child * n;
        const int locked = s->locks && s->locks[i] >= 0;
        if (row->player != s->me || (s->mode == BEST && !locked)) {
            memcpy(out, below, n * sizeof(float));
            for (int64_t a = 1; a < row->count; a++) {
                const float *restrict next = below + a * n;
                if (row->player != s->me)
                    for (int64_t h = 0; h < n; h++) out[h] += next[h];
                else
                    for (int64_t h = 0; h < n; h++) out[h] = out[h] > next[h] ? out[h] : next[h];
            }
            continue;
        }
        const float *restrict shares = shares_at(s, i, n);
        for (int64_t h = 0; h < n; h++) out[h] = 0;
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

INLINE float fold_amount(const Row *row, int me) {
    return (float)(row->player == me ? -row->amount : row->amount);
}

/* For each hand, the chance that the other player gets here with a hand that shares no card with
   it. `share` asks for that as a share of the chance over all hands, corrected for the river:
   summed over the river cards that `h` allows, the groups' values then have the weight that the
   hands fitting `h` have, to within 0.1%. (`h` allows 46 river cards, and any pair of hands 44.) */
static void fitting(const Problem *p, const Lanes *restrict chance, int share,
                    Lanes *restrict out) {
    const int64_t n = p->hands;
    Lanes all = {0}, by_card[52] = {{0}};
    for (int64_t h = 0; h < n; h++) {
        all += chance[h];
        by_card[p->cards[2 * h]] += chance[h];
        by_card[p->cards[2 * h + 1]] += chance[h];
    }
    Lanes scale;
    for (int k = 0; k < LANES; k++) scale[k] = !share ? 1 : all[k] > 0 ? 1 / all[k] : 0;
    const Lanes small = scale / 44;
    for (int64_t h = 0; h < n; h++) {
        const Lanes taken = by_card[p->cards[2 * h]] + by_card[p->cards[2 * h + 1]];
        out[h] = (all - taken + chance[h]) * scale;
        if (share) out[h] -= out[h] * taken * small;
    }
}

/* Copy between one table row per situation and one lane per situation. `rows[k]` belongs to lane k,
   or is NULL. Going by a few hands at a time keeps the copied parts in the fast memory. */
INLINE void copy_lanes(float *const *rows, Lanes *restrict lanes, int64_t n, int into_lanes) {
    for (int64_t start = 0; start < n; start += LANES) {
        const int64_t end = start + LANES < n ? start + LANES : n;
        for (int k = 0; k < LANES; k++) {
            float *restrict lane = (float *)lanes + k, *restrict row = rows[k];
            if (!row) continue;
            if (into_lanes)
                for (int64_t h = start; h < end; h++) lane[h * LANES] = row[h];
            else
                for (int64_t h = start; h < end; h++) row[h] = lane[h * LANES];
        }
    }
}

/* Play out one block of river bettings by groups. The chances to get here are in the first row of
   `river_reach`, and the values end up in the first row of `river_values`. */
static void play_river(const Problem *p, const Space *s, int me, int mode, int64_t block,
                       float *regrets, float *sums) {
    const int64_t first = p->river_starts[block];
    const int64_t *where = s->river_where;
    const Street river = {p->river + first, p->river_starts[block + 1] - first, me, mode,
                          s->river_reach, s->river_values, regrets, sums, s->shares,
                          s->river_where, NULL, NULL, NULL, NULL};
    go_down(&river, WIDE);
    for (int64_t i = 0; i < river.count; i++) {
        const Row *row = river.rows + i;
        if (row->kind == ACTS) continue;
        const Lanes *restrict chance = (const Lanes *)(river.reach + where[i] * WIDE);
        Lanes *restrict out = (Lanes *)(river.values + i * WIDE);
        Lanes amount, all = {0}, below = {0};
        memcpy(&amount, p->river_amounts + (first + i) * LANES, sizeof amount);
        for (int g = 0; g < GROUPS; g++) all += chance[g];
        if (row->kind == FOLDED) {
            const Lanes value = row->player == me ? -amount * all : amount * all;
            for (int g = 0; g < GROUPS; g++) out[g] = value;
        } else { /* everything below, minus everything above */
            for (int g = 0; g < GROUPS; g++) {
                out[g] = amount * (below + below + chance[g] - all);
                below += chance[g];
            }
        }
    }
    go_up(&river, WIDE);
}

/* Everything after the flop for one turn card and some river cards. `before` has the other
   player's chances at the start of each turn betting, and `after` gets the values there. */
static void visit_turn(const Problem *p, const Space *s, int me, int mode, int64_t card,
                       const int64_t *rivers, int64_t river_count, const float *before,
                       float *after) {
    const int64_t n = p->hands;
    const float *restrict alive = p->alive + card * n;
    float *regrets = p->turn_regrets + card * p->turn_slots * n;
    float *sums = p->turn_sums ? p->turn_sums + card * p->turn_slots * n : NULL;
    const float *habits = p->turn_habits ? p->turn_habits + card * p->turn_slots * n : NULL;
#define TURN(t)                                                                                    \
    {p->turn + p->turn_starts[t], p->turn_starts[(t) + 1] - p->turn_starts[t], me, mode,           \
     s->reach + (p->turn_starts[t] + (t)) * n, s->values + p->turn_starts[t] * n, regrets, sums,   \
     s->shares, s->where + p->turn_starts[t], NULL, NULL,                                          \
     habits ? p->turn_habit_shares + p->turn_starts[t] : NULL, habits}
    /* Places for the endings: first the blocks of rivers, then the folds as they come. */
    int64_t folds = p->blocks * LANES;
    memset(s->rows, 0, s->blocks * LANES * sizeof(float *));
    for (int64_t t = 0; t < p->turns; t++) {
        const Street turn = TURN(t);
        for (int64_t h = 0; h < n; h++) turn.reach[h] = before[t * n + h] * alive[h];
        go_down(&turn, n);
        for (int64_t i = 0; i < turn.count; i++)
            if (turn.rows[i].kind != ACTS)
                s->rows[turn.rows[i].kind == FOLDED ? folds++ : turn.rows[i].child] =
                    turn.reach + turn.where[i] * n;
    }
    memset(s->chance, 0, s->blocks * n * sizeof(Lanes));
    for (int64_t b = 0; b < s->blocks; b++)
        copy_lanes(s->rows + b * LANES, s->chance + b * n, n, 1);
    for (int64_t b = 0; b < s->blocks; b++)
        fitting(p, s->chance + b * n, b < p->blocks, s->values_in_lanes + b * n);
    memset(s->total, 0, p->blocks * n * sizeof(Lanes));
    for (int64_t k = 0; k < river_count; k++) {
        const int64_t runout = card * LEFT + rivers[k];
        const uint8_t *restrict group = p->groups + runout * n;
        const int64_t offset = (card * p->kind_count + p->kinds[runout]) * p->river_slots * WIDE;
        for (int64_t b = 0; b < p->blocks; b++) {
            Lanes *restrict in = (Lanes *)s->river_reach, *restrict out = (Lanes *)s->river_values;
            const Lanes *restrict chance = s->chance + b * n;
            Lanes *restrict total = s->total + b * n;
            memset(in, 0, GROUPS * sizeof(Lanes));
            for (int64_t h = 0; h < n; h++) in[group[h]] += chance[h];
            memset(in + GROUPS - 1, 0, sizeof(Lanes));
            play_river(p, s, me, mode, b, p->river_regrets + offset,
                       p->river_sums ? p->river_sums + offset : NULL);
            memset(out + GROUPS - 1, 0, sizeof(Lanes));
            for (int64_t h = 0; h < n; h++) total[h] += out[group[h]];
        }
    }
    const float scale = (float)(LEFT - 1) / river_count / 44;
    for (int64_t b = 0; b < p->blocks; b++) {
        Lanes *restrict value = s->values_in_lanes + b * n;
        const Lanes *restrict total = s->total + b * n;
        for (int64_t h = 0; h < n; h++) value[h] *= scale * total[h];
    }
    folds = p->blocks * LANES;
    for (int64_t t = 0; t < p->turns; t++) {
        const Street turn = TURN(t);
        for (int64_t i = 0; i < turn.count; i++)
            if (turn.rows[i].kind != ACTS)
                s->rows[turn.rows[i].kind == FOLDED ? folds++ : turn.rows[i].child] =
                    turn.values + i * n;
    }
    for (int64_t b = 0; b < s->blocks; b++)
        copy_lanes(s->rows + b * LANES, s->values_in_lanes + b * n, n, 0);
    for (int64_t t = 0; t < p->turns; t++) {
        const Street turn = TURN(t);
        for (int64_t i = 0; i < turn.count; i++) {
            if (turn.rows[i].kind != FOLDED) continue;
            const float amount = fold_amount(turn.rows + i, me);
            float *restrict value = turn.values + i * n;
            for (int64_t h = 0; h < n; h++) value[h] *= amount;
        }
        go_up(&turn, n);
        for (int64_t h = 0; h < n; h++) after[t * n + h] = turn.values[h] * alive[h];
    }
#undef TURN
}

/* Let early rounds, which were played badly, count for less. */
static void discount(float *restrict regrets, float *restrict sums, int64_t size, int64_t visit) {
    if (!visit) return;
    const double power = pow((double)visit, 1.5);
    const float gain = (float)(power / (power + 1));
    const float share = (float)pow((double)visit / (visit + 1), 2);
    for (int64_t i = 0; i < size; i++) regrets[i] *= regrets[i] > 0 ? gain : 0.5f;
    if (sums)
        for (int64_t i = 0; i < size; i++) sums[i] *= share;
}

/* Threads. Each round of learning has a piece of work for each of its turn cards. Whoever is free
   takes the next piece. Every piece writes to its own place, so the result does not depend on who
   does what. */
typedef struct {
    const Problem *p;
    Space *spaces;
    int64_t *turn_visits, *kind_visits;
    /* The work to do now. */
    int me, mode;
    const int64_t *turn_cards, *rivers;
    int64_t turn_count, river_count;
    const float *before; /* chances at the start of each turn betting */
    float *after;        /* values there, for each turn card */
    /* Who works. */
    pthread_t *threads;
    pthread_mutex_t lock;
    pthread_cond_t start, finish;
    int64_t next, open, round;
} Crew;

typedef struct { Crew *crew; Space *space; } Member;

static void age_turn(const Crew *c, int64_t card, const int64_t *rivers) {
    const Problem *p = c->p;
    const int64_t size = p->turn_slots * p->hands, river_size = p->river_slots * WIDE;
    discount(p->turn_regrets + card * size, p->turn_sums ? p->turn_sums + card * size : NULL, size,
             c->turn_visits[card]++);
    char seen[LEFT] = {0};
    for (int64_t k = 0; k < c->river_count; k++) {
        const int64_t kind = p->kinds[card * LEFT + rivers[k]], at = card * p->kind_count + kind;
        if (seen[kind]++) continue;
        discount(p->river_regrets + at * river_size,
                 p->river_sums ? p->river_sums + at * river_size : NULL, river_size,
                 c->kind_visits[at]++);
    }
}

static void do_piece(const Crew *c, const Space *s, int64_t piece) {
    const int64_t *rivers = c->rivers + piece * c->river_count, card = c->turn_cards[piece];
    if (c->mode == LEARN && c->me == 0) age_turn(c, card, rivers);
    visit_turn(c->p, s, c->me, c->mode, card, rivers, c->river_count, c->before,
               c->after + piece * c->p->turns * c->p->hands);
}

/* Take pieces until none are left. Call it, and get it back, with the lock held. */
static void work(Crew *c, const Space *space) {
    while (c->next < c->turn_count) {
        const int64_t piece = c->next++;
        pthread_mutex_unlock(&c->lock);
        do_piece(c, space, piece);
        pthread_mutex_lock(&c->lock);
        if (--c->open == 0) pthread_cond_signal(&c->finish);
    }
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

static void *help(void *argument) {
    const Member member = *(Member *)argument;
    Crew *c = member.crew;
    int64_t seen = 0;
    start_flushing();
    pthread_mutex_lock(&c->lock);
    while (c->round >= 0) {
        if (c->round == seen) {
            pthread_cond_wait(&c->start, &c->lock);
        } else {
            seen = c->round;
            work(c, member.space);
        }
    }
    pthread_mutex_unlock(&c->lock);
    return NULL;
}

static void work_together(Crew *c) {
    pthread_mutex_lock(&c->lock);
    c->next = 0;
    c->open = c->turn_count;
    c->round++;
    pthread_cond_broadcast(&c->start);
    work(c, c->spaces);
    while (c->open) pthread_cond_wait(&c->finish, &c->lock);
    pthread_mutex_unlock(&c->lock);
}

/* One round for player `me`. `reach`, `values` and `where` have a row for each flop situation, and
   the first row of `values` ends up with the value of each hand. */
static void one_side(Crew *c, int me, int mode, float *reach, float *values, float *before,
                     int64_t *where) {
    const Problem *p = c->p;
    const Space *s = c->spaces;
    const int64_t n = p->hands;
    const Street flop = {p->flop, p->flop_rows, me, mode, reach, values, p->regrets, p->sums,
                         s->shares, where, p->locks, p->locked, p->habit_shares,
                         p->habits};
    memcpy(reach, p->ranges + (1 - me) * n, n * sizeof(float));
    go_down(&flop, n);
    for (int64_t i = 0; i < flop.count; i++)
        if (flop.rows[i].kind == CARD_COMES)
            memcpy(before + flop.rows[i].child * n, reach + where[i] * n, n * sizeof(float));
    c->me = me;
    c->mode = mode;
    c->before = before;
    work_together(c);
    const float scale = (float)LEFT / c->turn_count / 45; /* a pair of hands allows 45 turn cards */
    for (int64_t i = 0; i < flop.count; i++) {
        const Row *row = flop.rows + i;
        float *restrict out = values + i * n;
        if (row->kind == CARD_COMES) {
            memset(out, 0, n * sizeof(float));
            for (int64_t k = 0; k < c->turn_count; k++) {
                const float *restrict from = c->after + (k * p->turns + row->child) * n;
                for (int64_t h = 0; h < n; h++) out[h] += scale * from[h];
            }
        } else if (row->kind == FOLDED) {
            float *lane[LANES] = {reach + where[i] * n};
            memset(s->chance, 0, n * sizeof(Lanes));
            copy_lanes(lane, s->chance, n, 1);
            fitting(p, s->chance, 0, s->total);
            const float amount = fold_amount(row, me);
            for (int64_t h = 0; h < n; h++) out[h] = amount * s->total[h][0];
        }
    }
    go_up(&flop, n);
}

static void *grab(int64_t size) {
    void *memory = NULL;
    return posix_memalign(&memory, 64, size + 64) ? NULL : memory;
}

/* Learn for `rounds` rounds, or work out values if `out` is given. Each round uses `turn_count` turn
   cards and `river_count` river cards for each of them, in the given orders. Returns 0, or -1 if
   there was not enough memory. */
static int run(const Problem *p, int64_t rounds, int64_t turn_count, int64_t river_count,
               const int64_t *turn_order, const int64_t *river_order, int me, int best, float *out) {
    const int64_t n = p->hands, rows = p->turn_starts[p->turns], row = n * sizeof(float);
    int64_t folds = 0, most_moves = 1, most_rivers = 1;
    for (int64_t i = 0; i < rows; i++) folds += p->turn[i].kind == FOLDED;
    for (int64_t i = 0; i < p->flop_rows; i++)
        if (p->flop[i].count > most_moves) most_moves = p->flop[i].count;
    for (int64_t i = 0; i < rows; i++)
        if (p->turn[i].count > most_moves) most_moves = p->turn[i].count;
    for (int64_t i = 0; i < p->river_starts[p->blocks]; i++)
        if (p->river[i].count > most_moves) most_moves = p->river[i].count;
    for (int64_t b = 0; b < p->blocks; b++)
        if (p->river_starts[b + 1] - p->river_starts[b] > most_rivers)
            most_rivers = p->river_starts[b + 1] - p->river_starts[b];
    const int64_t lanes_row = n * sizeof(Lanes), river_row = WIDE * sizeof(float);
    const int64_t blocks = p->blocks + (folds + LANES - 1) / LANES;
    Crew c = {.p = p, .turn_count = turn_count, .river_count = river_count};
    float *reach = grab((p->flop_rows + 1) * row), *values = grab(p->flop_rows * row);
    float *before = grab(p->turns * row);
    int64_t *where = grab(p->flop_rows * sizeof(int64_t));
    int64_t *cards = grab(turn_count * sizeof(int64_t));
    int64_t *rivers = grab(turn_count * river_count * sizeof(int64_t));
    int64_t started = 1, position = 0, river_position[LEFT] = {0};
    c.after = grab(turn_count * p->turns * row);
    c.turn_visits = calloc(LEFT, sizeof(int64_t));
    c.kind_visits = calloc(LEFT * p->kind_count, sizeof(int64_t));
    c.spaces = calloc(p->threads, sizeof(Space));
    c.threads = calloc(p->threads, sizeof(pthread_t));
    Member *members = calloc(p->threads, sizeof(Member));
    int ready = reach && values && before && where && cards && rivers && c.after &&
                c.turn_visits && c.kind_visits && c.spaces && c.threads && members;
    for (int64_t k = 0; ready && k < p->threads; k++) {
        const int64_t widest = row > WIDE * 4 ? row : WIDE * 4;
        c.spaces[k] = (Space){
            .where = grab(rows * sizeof(int64_t)), .reach = grab((rows + p->turns) * row),
            .values = grab(rows * row), .river_where = grab(most_rivers * sizeof(int64_t)),
            .river_reach = grab(most_rivers * river_row),
            .river_values = grab(most_rivers * river_row),
            .shares = grab((most_moves + 1) * widest), .blocks = blocks,
            .rows = grab(blocks * LANES * sizeof(float *)), .chance = grab(blocks * lanes_row),
            .values_in_lanes = grab(blocks * lanes_row), .total = grab(p->blocks * lanes_row)};
        const Space *s = c.spaces + k;
        ready = s->where && s->reach && s->values && s->river_where && s->river_reach &&
                s->river_values && s->shares && s->rows && s->chance && s->values_in_lanes &&
                s->total;
    }
    if (ready) {
        pthread_mutex_init(&c.lock, NULL);
        pthread_cond_init(&c.start, NULL);
        pthread_cond_init(&c.finish, NULL);
        /* With fewer threads than asked for, the others do the work. */
        for (; started < p->threads; started++) {
            members[started] = (Member){&c, c.spaces + started};
            if (pthread_create(c.threads + started, NULL, help, members + started)) break;
        }
        const unsigned flushing = start_flushing();
        c.turn_cards = cards;
        c.rivers = rivers;
        for (int64_t round = 0; round < rounds; round++) {
            for (int64_t k = 0; k < turn_count; k++) {
                const int64_t card = cards[k] = turn_order[position];
                position = (position + 1) % LEFT;
                for (int64_t r = 0; r < river_count; r++) {
                    rivers[k * river_count + r] =
                        river_order[card * (LEFT - 1) + river_position[card]];
                    river_position[card] = (river_position[card] + 1) % (LEFT - 1);
                }
            }
            if (out) {
                one_side(&c, me, best ? BEST : AVERAGE, reach, values, before, where);
                memcpy(out, values, row);
            } else {
                discount(p->regrets, p->sums, p->flop_slots * n, round);
                for (int side = 0; side < 2; side++)
                    one_side(&c, side, LEARN, reach, values, before, where);
            }
        }
        stop_flushing(flushing);
        pthread_mutex_lock(&c.lock);
        c.round = -1;
        pthread_cond_broadcast(&c.start);
        pthread_mutex_unlock(&c.lock);
        for (int64_t k = 1; k < started; k++) pthread_join(c.threads[k], NULL);
        pthread_mutex_destroy(&c.lock);
        pthread_cond_destroy(&c.start);
        pthread_cond_destroy(&c.finish);
    }
    for (int64_t k = 0; c.spaces && k < p->threads; k++) {
        Space *s = c.spaces + k;
        free(s->where); free(s->reach); free(s->values); free(s->river_where); free(s->river_reach);
        free(s->river_values); free(s->shares); free(s->rows); free(s->chance);
        free(s->values_in_lanes); free(s->total);
    }
    free(reach); free(values); free(before); free(where); free(cards); free(rivers);
    free(c.after); free(c.turn_visits); free(c.kind_visits); free(c.spaces);
    free(c.threads); free(members);
    return ready ? 0 : -1;
}

EXPORT int flop_learn(const Problem *p, int64_t rounds, int64_t turn_count, int64_t river_count,
                      const int64_t *turn_order, const int64_t *river_order) {
    return run(p, rounds, turn_count, river_count, turn_order, river_order, 0, 0, NULL);
}

/* Each hand's value for `me` against the average strategy: with the best reply, or with the average
   strategy as well. */
EXPORT int flop_values(const Problem *p, int me, int best, const int64_t *turn_order,
                       const int64_t *river_order, float *out) {
    return run(p, 1, LEFT, LEFT - 1, turn_order, river_order, me, best, out);
}

static int compare_keys(const void *a, const void *b) {
    const int64_t x = *(const int64_t *)a, y = *(const int64_t *)b;
    return (x > y) - (x < y);
}

/* What the cards to come do. `left` has the 49 cards not on the flop, and `weights` how much each
   hand counts when the hands are divided into groups of equal weight. */
EXPORT int flop_prepare(const int64_t *board, const int64_t *left, const int64_t *cards,
                        int64_t hands, const float *weights, float *alive, uint8_t *groups) {
    int64_t *order = malloc(hands * sizeof(int64_t));
    if (!order) return -1;
    for (int64_t t = 0; t < LEFT; t++)
        for (int64_t h = 0; h < hands; h++)
            alive[t * hands + h] = cards[2 * h] != left[t] && cards[2 * h + 1] != left[t];
    for (int64_t runout = 0; runout < LEFT * LEFT; runout++) {
        const int64_t t = runout / LEFT, r = runout % LEFT;
        if (r <= t) continue;
        int64_t seven[7] = {board[0], board[1], board[2], left[t], left[r]}, count = 0;
        double all = 0, below = 0;
        for (int64_t h = 0; h < hands; h++) {
            if (!alive[t * hands + h] || !alive[r * hands + h]) continue;
            seven[5] = cards[2 * h];
            seven[6] = cards[2 * h + 1];
            order[count++] = (int64_t)hand_value(seven, 7) << 16 | h;
            all += weights[h];
        }
        qsort(order, count, sizeof(int64_t), compare_keys);
        uint8_t *group = groups + runout * hands;
        for (int64_t h = 0; h < hands; h++) group[h] = GROUPS - 1;
        for (int64_t start = 0, end; start < count; start = end) {
            double weight = 0;
            for (end = start; end < count && order[end] >> 16 == order[start] >> 16; end++)
                weight += weights[order[end] & 0xffff];
            const int64_t place = (int64_t)((below + weight / 2) / all * (GROUPS - 1));
            below += weight;
            for (int64_t k = start; k < end; k++)
                group[order[k] & 0xffff] = (uint8_t)(place < GROUPS - 1 ? place : GROUPS - 2);
        }
        memcpy(groups + (r * LEFT + t) * hands, group, hands);
    }
    free(order);
    return 0;
}

/* Lets flop.py check that it was written for this version of the file. */
EXPORT int64_t flop_problem_size(void) { return sizeof(Problem); }

EXPORT int64_t flop_lanes(void) { return LANES; }

/* Python only needs this to accept the file as a module. flop.py calls the functions above. */
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_flop", NULL, -1, NULL,
                                    NULL, NULL, NULL, NULL};

PyMODINIT_FUNC PyInit__flop(void) { return PyModule_Create(&module); }
