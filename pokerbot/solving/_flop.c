/* The number-heavy part of flop.py, which explains the method and prepares the tables.

   Every table has one column per hand, for the hands possible on the flop. Hands that a later card
   makes impossible stay in the tables with a chance of zero. _betting.h explains `reach` and
   `values`.

   On the river, hands are put into groups by strength, and the betting is played out by groups.
   Many endings of the turn have the same river betting apart from the amounts, so LANES of them
   are worked out side by side, as one block. */

#include <pthread.h>

#define QUICK_SHARES
#include "_betting.h"
#include "../shared/_hand_value.h"

#ifdef __AVX512F__
#define LANES 16
#else
#define LANES 8
#endif
#define GROUPS 64          /* the last one is for hands that the river card makes impossible */
#define WIDE (GROUPS * LANES)
#define LEFT 49            /* cards that can come on the turn */

typedef float Lanes __attribute__((vector_size(LANES * sizeof(float))));

/* The turn uses SHOWDOWN like CARD_COMES. Where a card comes, `child` of a row is the number of the
   betting after it: on the flop the turn's, and on the turn `block * LANES + lane` for the river.
   After an all in, the later bettings are nothing but the showdown. */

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
    int64_t most_moves, most_rows; /* in any situation, and in any river betting */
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

/* Turn betting number `t` of the work on one turn card. The numbers of all turn bettings lie one
   after the other, and in `reach` each has one row more than it has situations. */
static Street turn_betting(const Problem *p, const Space *s, int me, int mode, int64_t card,
                           int64_t t) {
    const int64_t n = p->hands, first = p->turn_starts[t], offset = card * p->turn_slots * n;
    return (Street){p->turn + first, p->turn_starts[t + 1] - first, me, mode,
                    s->reach + (first + t) * n, s->values + first * n, p->turn_regrets + offset,
                    p->turn_sums ? p->turn_sums + offset : NULL, s->shares, s->where + first,
                    NULL, NULL, p->turn_habits ? p->turn_habit_shares + first : NULL,
                    p->turn_habits ? p->turn_habits + offset : NULL};
}

/* Point `s->rows` at the row of each ending of the turn, in `reach` or in `values`: first the lanes
   of the river blocks, then the folds as they come. `folds` is the place for the next fold. */
static int64_t find_endings(const Space *s, const Street *turn, int64_t n, int values,
                            int64_t folds) {
    for (int64_t i = 0; i < turn->count; i++) {
        const Row *row = turn->rows + i;
        if (row->kind == ACTS) continue;
        s->rows[row->kind == FOLDED ? folds++ : row->child] =
            values ? turn->values + i * n : turn->reach + turn->where[i] * n;
    }
    return folds;
}

/* Play out all river bettings after one turn and river card, and add what each hand wins to
   `s->total`. */
static void play_rivers(const Problem *p, const Space *s, int me, int mode, int64_t card,
                        int64_t river) {
    const int64_t n = p->hands, runout = card * LEFT + river;
    const uint8_t *restrict group = p->groups + runout * n;
    const int64_t offset = (card * p->kind_count + p->kinds[runout]) * p->river_slots * WIDE;
    for (int64_t b = 0; b < p->blocks; b++) {
        Lanes *restrict in = (Lanes *)s->river_reach, *restrict out = (Lanes *)s->river_values;
        const Lanes *restrict chance = s->chance + b * n;
        Lanes *restrict total = s->total + b * n;
        memset(in, 0, GROUPS * sizeof(Lanes));
        for (int64_t h = 0; h < n; h++) in[group[h]] += chance[h];
        memset(in + GROUPS - 1, 0, sizeof(Lanes)); /* the hands that are impossible now */
        play_river(p, s, me, mode, b, p->river_regrets + offset,
                   p->river_sums ? p->river_sums + offset : NULL);
        memset(out + GROUPS - 1, 0, sizeof(Lanes));
        for (int64_t h = 0; h < n; h++) total[h] += out[group[h]];
    }
}

/* Everything after the flop for one turn card and some river cards. `before` has the other
   player's chances at the start of each turn betting, and `after` gets the values there. */
static void visit_turn(const Problem *p, const Space *s, int me, int mode, int64_t card,
                       const int64_t *rivers, int64_t river_count, const float *before,
                       float *after) {
    const int64_t n = p->hands;
    const float *restrict alive = p->alive + card * n;
    /* Down the turn, and the chances at its endings into lanes. */
    int64_t folds = p->blocks * LANES;
    memset(s->rows, 0, s->blocks * LANES * sizeof(float *));
    for (int64_t t = 0; t < p->turns; t++) {
        const Street turn = turn_betting(p, s, me, mode, card, t);
        for (int64_t h = 0; h < n; h++) turn.reach[h] = before[t * n + h] * alive[h];
        go_down(&turn, n);
        folds = find_endings(s, &turn, n, 0, folds);
    }
    memset(s->chance, 0, s->blocks * n * sizeof(Lanes));
    for (int64_t b = 0; b < s->blocks; b++)
        copy_lanes(s->rows + b * LANES, s->chance + b * n, n, 1);
    /* The values there: of folds right away, and of the rest from the rivers. */
    for (int64_t b = 0; b < s->blocks; b++)
        fitting(p, s->chance + b * n, b < p->blocks, s->values_in_lanes + b * n);
    memset(s->total, 0, p->blocks * n * sizeof(Lanes));
    for (int64_t k = 0; k < river_count; k++) play_rivers(p, s, me, mode, card, rivers[k]);
    const float scale = (float)(LEFT - 1) / river_count / 44;
    for (int64_t b = 0; b < p->blocks; b++) {
        Lanes *restrict value = s->values_in_lanes + b * n;
        const Lanes *restrict total = s->total + b * n;
        for (int64_t h = 0; h < n; h++) value[h] *= scale * total[h];
    }
    /* Out of the lanes again, and up the turn. */
    folds = p->blocks * LANES;
    for (int64_t t = 0; t < p->turns; t++) {
        const Street turn = turn_betting(p, s, me, mode, card, t);
        folds = find_endings(s, &turn, n, 1, folds);
    }
    for (int64_t b = 0; b < s->blocks; b++)
        copy_lanes(s->rows + b * LANES, s->values_in_lanes + b * n, n, 0);
    for (int64_t t = 0; t < p->turns; t++) {
        const Street turn = turn_betting(p, s, me, mode, card, t);
        for (int64_t i = 0; i < turn.count; i++) {
            if (turn.rows[i].kind != FOLDED) continue;
            const float amount = fold_amount(turn.rows + i, me);
            float *restrict value = turn.values + i * n;
            for (int64_t h = 0; h < n; h++) value[h] *= amount;
        }
        go_up(&turn, n);
        for (int64_t h = 0; h < n; h++) after[t * n + h] = turn.values[h] * alive[h];
    }
}

/* Threads. Each round of learning has a piece of work for each of its turn cards. Whoever is free
   takes the next piece. Every piece writes to its own place, so the result does not depend on who
   does what. */
typedef struct Crew Crew;
typedef struct { Crew *crew; Space *space; } Member;
struct Crew {
    const Problem *p;
    Space *spaces;
    int64_t *turn_visits, *kind_visits; /* how often each was learned from */
    /* The flop: a row for each situation. */
    float *reach, *values;
    int64_t *where;
    /* The work to do now. */
    int me, mode;
    int64_t *turn_cards, *rivers;
    int64_t turn_count, river_count;
    float *before; /* chances at the start of each turn betting */
    float *after;  /* values there, for each turn card */
    /* Who works. */
    pthread_t *threads;
    Member *members;
    int64_t started;
    pthread_mutex_t lock;
    pthread_cond_t start, finish;
    int64_t next, open, round;
};

/* Lower what is known about a turn card and these rivers, before learning from them again. */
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

/* What a thread does: a share of each round, until `round` is negative. */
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

/* Get all pieces of one round done. */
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

/* One round for player `me`. The first row of `c->values` ends up with the value of each hand. */
static void one_side(Crew *c, int me, int mode) {
    const Problem *p = c->p;
    const Space *s = c->spaces;
    const int64_t n = p->hands;
    const Street flop = {p->flop, p->flop_rows, me, mode, c->reach, c->values, p->regrets, p->sums,
                         s->shares, c->where, p->locks, p->locked, p->habit_shares, p->habits};
    memcpy(flop.reach, p->ranges + (1 - me) * n, n * sizeof(float));
    go_down(&flop, n);
    for (int64_t i = 0; i < flop.count; i++)
        if (flop.rows[i].kind == CARD_COMES)
            memcpy(c->before + flop.rows[i].child * n, flop.reach + flop.where[i] * n,
                   n * sizeof(float));
    c->me = me;
    c->mode = mode;
    work_together(c);
    const float scale = (float)LEFT / c->turn_count / 45; /* a pair of hands allows 45 turn cards */
    for (int64_t i = 0; i < flop.count; i++) {
        const Row *row = flop.rows + i;
        float *restrict out = flop.values + i * n;
        if (row->kind == CARD_COMES) {
            memset(out, 0, n * sizeof(float));
            for (int64_t k = 0; k < c->turn_count; k++) {
                const float *restrict from = c->after + (k * p->turns + row->child) * n;
                for (int64_t h = 0; h < n; h++) out[h] += scale * from[h];
            }
        } else if (row->kind == FOLDED) {
            float *lane[LANES] = {flop.reach + flop.where[i] * n};
            memset(s->chance, 0, n * sizeof(Lanes));
            copy_lanes(lane, s->chance, n, 1);
            fitting(p, s->chance, 0, s->total);
            const float amount = fold_amount(row, me);
            for (int64_t h = 0; h < n; h++) out[h] = amount * s->total[h][0];
        }
    }
    go_up(&flop, n);
}

/* Memory that begins where the widest registers read it fastest. */
static void *room(int64_t size) {
    void *memory = NULL;
    return posix_memalign(&memory, 64, size + 64) ? NULL : memory;
}

/* Get the memory for one thread. Returns 0 if there is not enough. */
static int make_space(const Problem *p, Space *s) {
    const int64_t rows = p->turn_starts[p->turns], row = p->hands * sizeof(float);
    const int64_t lanes_row = p->hands * sizeof(Lanes), river_row = WIDE * sizeof(float);
    int64_t folds = 0;
    for (int64_t i = 0; i < rows; i++) folds += p->turn[i].kind == FOLDED;
    const int64_t blocks = p->blocks + (folds + LANES - 1) / LANES;
    *s = (Space){
        .where = room(rows * sizeof(int64_t)),
        .reach = room((rows + p->turns) * row),
        .values = room(rows * row),
        .river_where = room(p->most_rows * sizeof(int64_t)),
        .river_reach = room(p->most_rows * river_row),
        .river_values = room(p->most_rows * river_row),
        .shares = room((p->most_moves + 1) * (row > river_row ? row : river_row)),
        .blocks = blocks,
        .rows = room(blocks * LANES * sizeof(float *)),
        .chance = room(blocks * lanes_row),
        .values_in_lanes = room(blocks * lanes_row),
        .total = room(p->blocks * lanes_row)};
    return s->where && s->reach && s->values && s->river_where && s->river_reach &&
           s->river_values && s->shares && s->rows && s->chance && s->values_in_lanes && s->total;
}

static void free_space(Space *s) {
    free(s->where); free(s->reach); free(s->values); free(s->river_where); free(s->river_reach);
    free(s->river_values); free(s->shares); free(s->rows); free(s->chance);
    free(s->values_in_lanes); free(s->total);
}

/* Get the memory for all work. Returns 0 if there is not enough. `free_crew` has to follow. */
static int make_crew(Crew *c) {
    const Problem *p = c->p;
    const int64_t row = p->hands * sizeof(float);
    c->reach = room((p->flop_rows + 1) * row);
    c->values = room(p->flop_rows * row);
    c->before = room(p->turns * row);
    c->where = room(p->flop_rows * sizeof(int64_t));
    c->turn_cards = room(c->turn_count * sizeof(int64_t));
    c->rivers = room(c->turn_count * c->river_count * sizeof(int64_t));
    c->after = room(c->turn_count * p->turns * row);
    c->turn_visits = calloc(LEFT, sizeof(int64_t));
    c->kind_visits = calloc(LEFT * p->kind_count, sizeof(int64_t));
    c->spaces = calloc(p->threads, sizeof(Space));
    c->threads = calloc(p->threads, sizeof(pthread_t));
    c->members = calloc(p->threads, sizeof(Member));
    int ready = c->reach && c->values && c->before && c->where && c->turn_cards && c->rivers &&
                c->after && c->turn_visits && c->kind_visits && c->spaces && c->threads &&
                c->members;
    for (int64_t k = 0; ready && k < p->threads; k++) ready = make_space(p, c->spaces + k);
    return ready;
}

static void free_crew(Crew *c) {
    for (int64_t k = 0; c->spaces && k < c->p->threads; k++) free_space(c->spaces + k);
    free(c->reach); free(c->values); free(c->before); free(c->where); free(c->turn_cards);
    free(c->rivers); free(c->after); free(c->turn_visits); free(c->kind_visits); free(c->spaces);
    free(c->threads); free(c->members);
}

static void start_threads(Crew *c) {
    pthread_mutex_init(&c->lock, NULL);
    pthread_cond_init(&c->start, NULL);
    pthread_cond_init(&c->finish, NULL);
    /* The thread that calls this is the first one. If others can't start, the rest do the work. */
    for (c->started = 1; c->started < c->p->threads; c->started++) {
        Member *member = c->members + c->started;
        *member = (Member){c, c->spaces + c->started};
        if (pthread_create(c->threads + c->started, NULL, help, member)) break;
    }
}

static void stop_threads(Crew *c) {
    pthread_mutex_lock(&c->lock);
    c->round = -1;
    pthread_cond_broadcast(&c->start);
    pthread_mutex_unlock(&c->lock);
    for (int64_t k = 1; k < c->started; k++) pthread_join(c->threads[k], NULL);
    pthread_mutex_destroy(&c->lock);
    pthread_cond_destroy(&c->start);
    pthread_cond_destroy(&c->finish);
}

/* The orders in which the cards come, and how far we are in them. */
typedef struct {
    const int64_t *turns, *rivers; /* each turn card has an order of rivers */
    int64_t turn, river[LEFT];
} Deck;

/* Deal the turn and river cards for the next round. */
static void deal(Crew *c, Deck *deck) {
    for (int64_t k = 0; k < c->turn_count; k++) {
        const int64_t card = c->turn_cards[k] = deck->turns[deck->turn];
        deck->turn = (deck->turn + 1) % LEFT;
        for (int64_t r = 0; r < c->river_count; r++) {
            c->rivers[k * c->river_count + r] =
                deck->rivers[card * (LEFT - 1) + deck->river[card]];
            deck->river[card] = (deck->river[card] + 1) % (LEFT - 1);
        }
    }
}

/* Learn for `rounds` rounds, or work out values if `out` is given. Each round uses `turn_count`
   turn cards and `river_count` river cards for each of them, in the given orders. Returns 0, or -1
   if there was not enough memory. */
static int run(const Problem *p, int64_t rounds, int64_t turn_count, int64_t river_count,
               const int64_t *turn_order, const int64_t *river_order, int me, int best,
               float *out) {
    Crew c = {.p = p, .turn_count = turn_count, .river_count = river_count};
    Deck deck = {.turns = turn_order, .rivers = river_order};
    const int ready = make_crew(&c);
    if (ready) {
        start_threads(&c);
        const unsigned flushing = start_flushing();
        for (int64_t round = 0; round < rounds; round++) {
            deal(&c, &deck);
            if (out) {
                one_side(&c, me, best ? BEST : AVERAGE);
                memcpy(out, c.values, p->hands * sizeof(float));
            } else {
                discount(p->regrets, p->sums, p->flop_slots * p->hands, round);
                for (int side = 0; side < 2; side++) one_side(&c, side, LEARN);
            }
        }
        stop_flushing(flushing);
        stop_threads(&c);
    }
    free_crew(&c);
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

/* Put the hands in `order`, from weak to strong, into groups of about equal weight. Each entry of
   `order` has the value of a hand, and its number in the last 16 bits. */
static void make_groups(const int64_t *order, int64_t count, const float *weights, double all,
                        uint8_t *group) {
    double below = 0;
    for (int64_t start = 0, end; start < count; start = end) {
        double weight = 0; /* of the hands that are equal to this one */
        for (end = start; end < count && order[end] >> 16 == order[start] >> 16; end++)
            weight += weights[order[end] & 0xffff];
        const int64_t place = (int64_t)((below + weight / 2) / all * (GROUPS - 1));
        below += weight;
        for (int64_t k = start; k < end; k++)
            group[order[k] & 0xffff] = (uint8_t)(place < GROUPS - 1 ? place : GROUPS - 2);
    }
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
    for (int64_t t = 0; t < LEFT; t++)
        for (int64_t r = t + 1; r < LEFT; r++) {
            int64_t seven[7] = {board[0], board[1], board[2], left[t], left[r]}, count = 0;
            double all = 0;
            for (int64_t h = 0; h < hands; h++) {
                if (!alive[t * hands + h] || !alive[r * hands + h]) continue;
                seven[5] = cards[2 * h];
                seven[6] = cards[2 * h + 1];
                order[count++] = (int64_t)hand_value(seven, 7) << 16 | h;
                all += weights[h];
            }
            qsort(order, count, sizeof(int64_t), by_size);
            uint8_t *group = groups + (t * LEFT + r) * hands;
            for (int64_t h = 0; h < hands; h++) group[h] = GROUPS - 1;
            make_groups(order, count, weights, all, group);
            /* It makes no difference which card comes first. */
            memcpy(groups + (r * LEFT + t) * hands, group, hands);
        }
    free(order);
    return 0;
}

/* Lets flop.py check that it was written for this version of the file. */
EXPORT int64_t flop_problem_size(void) { return sizeof(Problem); }

EXPORT int64_t flop_lanes(void) { return LANES; }
