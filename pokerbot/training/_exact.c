/* The number-heavy part of exact.py, which explains the method and prepares the tables.

   It values one flop: what each hand of one player ("me") wins on average against the other
   player's strategy, from every point where the betting can reach the flop.

   `reach` is how likely the other player is to have played this way with each hand. `values` is
   what I win with each hand, weighted by that chance and averaged over the cards to come. */

#include "../shared/_common.h"
#include "../shared/_hand_value.h"

#define HANDS 1326
#define STRIDE 1328     /* room for one number per hand, rounded up to a multiple of LANES */
#define LANES 16        /* how many finished situations are worked out side by side */
#define RIVER_BATCH 12  /* river starts walked together: more no longer fit the cache */
#define MAX_MARGIN 990  /* the hands an opponent can hold on the river */

enum { ACTS, FOLDED, SHOWDOWN };
enum { FLOP = 1, TURN, RIVER };
enum { TOO_SMALL = -1, NO_GROUP, DONE }; /* how the work can end */

/* One betting situation. It must match `ROW` in c_exact.py. */
typedef struct {
    int64_t kind, street;
    int64_t player; /* who acts, or who folded */
    int64_t child, count;
    int64_t slot;   /* the row of `shares` for the first action */
    int64_t amount; /* what the loser has put in */
    int64_t raise;  /* the raise that untrained strong hands make, or -1 */
    double call_from; /* the strength from which other untrained hands call or check */
} Row;

/* Everything about one flop. It must match `Job` in c_exact.py. */
typedef struct {
    const Row *rows;
    int64_t row_count;
    int64_t me, best_from; /* from this street on I play perfectly, before it my strategy */
    double raise_from;     /* the strength from which untrained hands raise */
    /* By player and street: the chance of each action (rows) for each group (columns). It is
       negative where training never came. */
    const float *shares[2][4];
    int64_t groups[4];
    const int64_t *starts; /* the situations that begin the flop */
    int64_t start_count;
    const int64_t *flop;
    /* Suit changes, four numbers each, that turn the board into itself. The cards to come leave
       out those that are the same as another one but for such a change. */
    const int64_t *flop_suits;
    int64_t flop_suit_count, turn_count;
    const int64_t *turns, *turn_groups, *turn_suits, *turn_suit_starts;
    const double *turn_weights; /* one over the cards left, times those that a card stands for */
    const int64_t *rivers, *river_starts; /* rivers of turn t: river_starts[t] to [t + 1] */
    const double *river_weights;
    const int64_t *river_groups; /* for each margin, from -MAX_MARGIN */
} Job;

/* GCC and Clang turn these into whichever wide registers the processor has. */
typedef float Lanes __attribute__((vector_size(LANES * sizeof(float))));

/* Pick lanes out of two: from 0 for the first one, from LANES for the second. */
#if defined(__clang__) || __GNUC__ >= 12
#define SHUFFLE(a, b, ...) __builtin_shufflevector(a, b, __VA_ARGS__)
#else
typedef int32_t Places __attribute__((vector_size(LANES * sizeof(int32_t))));
#define SHUFFLE(a, b, ...) __builtin_shuffle(a, b, (Places){__VA_ARGS__})
#endif

/* The hands that are possible on one board, from weak to strong. */
typedef struct {
    int count, end_count;
    uint8_t high[HANDS], low[HANDS]; /* their two cards */
    int32_t before[HANDS];           /* their places on the street before */
    int32_t group[HANDS];
    int32_t ends[HANDS];             /* where each run of equal hands ends */
    double strength[HANDS];          /* the share of random hands beaten now, ties half */
} Cards;

/* A betting situation on one board. */
typedef struct {
    int64_t row, child;
    int64_t from; /* for the first spots of a street: the spot on the street before */
    float *reach, *values;
} Spot;

typedef struct {
    const Job *job;
    Spot *spots;
    float *numbers;
    int64_t used, room; /* how many of the `numbers` are taken, and how many there are */
    Cards every, flop, turn, rivers[48];
} Work;

static inline int hand_number(int high, int low) { return high * (high - 1) / 2 + low; }

/* Whether there is room for this many more spots after the first `end`, with both their rows. */
static int fits(const Work *w, int64_t end, int64_t more) {
    return end + more <= w->room / (2 * STRIDE) && w->used + more * 2 * STRIDE <= w->room;
}

static float *take(Work *w) {
    w->used += STRIDE;
    return w->numbers + w->used - STRIDE;
}

/* Finished hands. The other player cannot hold my cards, so hands that share a card are left out
   by keeping sums for each card. */

static void fold_values(const Cards *c, const Lanes *chance, Lanes *result) {
    Lanes all = {0}, by_card[52] = {{0}};
    for (int h = 0; h < c->count; h++) {
        all += chance[h];
        by_card[c->high[h]] += chance[h];
        by_card[c->low[h]] += chance[h];
    }
    /* My exact hand was taken out twice. */
    for (int h = 0; h < c->count; h++)
        result[h] = all - by_card[c->high[h]] - by_card[c->low[h]] + chance[h];
}

static void showdown_values(const Cards *c, const Lanes *chance, Lanes *result) {
    Lanes all = {0}, by_card[52] = {{0}}, below = {0}, below_by_card[52] = {{0}};
    for (int h = 0; h < c->count; h++) {
        all += chance[h];
        by_card[c->high[h]] += chance[h];
        by_card[c->low[h]] += chance[h];
    }
    /* Weaker minus stronger hands = weaker, plus weaker or equal, minus all. */
    int start = 0;
    for (int e = 0; e < c->end_count; e++) {
        const int end = c->ends[e];
        for (int h = start; h < end; h++)
            result[h] = below - below_by_card[c->high[h]] - below_by_card[c->low[h]] -
                        (all - by_card[c->high[h]] - by_card[c->low[h]]);
        for (int h = start; h < end; h++) {
            below += chance[h];
            below_by_card[c->high[h]] += chance[h];
            below_by_card[c->low[h]] += chance[h];
        }
        for (int h = start; h < end; h++)
            result[h] += below - below_by_card[c->high[h]] - below_by_card[c->low[h]];
        start = end;
    }
}

/* Rows become columns. Each of the four rounds shuffles the first half of the rows into the
   second, like a deck of cards. */
static inline void transpose(Lanes r[LANES]) {
    for (int round = 0; round < 4; round++) {
        Lanes t[LANES];
        for (int i = 0; i < LANES / 2; i++) {
            const Lanes a = r[i], b = r[i + LANES / 2];
            t[2 * i] = SHUFFLE(a, b, 0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
            t[2 * i + 1] =
                SHUFFLE(a, b, 8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
        }
        memcpy(r, t, sizeof t);
    }
}

static void finish(const Cards *c, int64_t kind, Spot *const *spots, const float *amounts,
                   int count) {
    Lanes chance[STRIDE] = {{0}}, result[STRIDE], block[LANES];
    for (int h = 0; h < c->count; h += LANES) {
        memset(block, 0, sizeof block);
        for (int k = 0; k < count; k++) memcpy(&block[k], spots[k]->reach + h, sizeof block[k]);
        transpose(block);
        memcpy(&chance[h], block, sizeof block);
    }
    if (kind == SHOWDOWN) showdown_values(c, chance, result);
    else fold_values(c, chance, result);
    for (int h = 0; h < c->count; h += LANES) {
        memcpy(block, &result[h], sizeof block);
        transpose(block);
        for (int k = 0; k < count; k++) {
            block[k] *= amounts[k];
            memcpy(spots[k]->values + h, &block[k], sizeof block[k]);
        }
    }
}

/* Cards. */

static void every_hand(Cards *c) {
    c->count = 0;
    for (int high = 1; high < 52; high++)
        for (int low = 0; low < high; low++, c->count++)
            c->high[c->count] = high, c->low[c->count] = low;
}

/* Fill in `c` for a board. `groups` is looked up by hand number, or on the river by margin.
   Returns NO_GROUP if a river margin has none. */
static int set_cards(Cards *c, const Cards *before, const int64_t *board, int board_count,
                     const int64_t *groups) {
    int64_t cards[7], order[HANDS];
    int count = 0;
    memcpy(cards, board, board_count * sizeof *cards);
    for (int h = 0; h < before->count; h++) {
        const int high = before->high[h], low = before->low[h];
        int possible = 1;
        for (int i = 0; i < board_count; i++) possible &= board[i] != high && board[i] != low;
        if (!possible) continue;
        cards[board_count] = high, cards[board_count + 1] = low;
        order[count++] = (int64_t)hand_value(cards, board_count + 2) << 16 | h;
    }
    qsort(order, count, sizeof *order, by_size);
    c->count = count;
    c->end_count = 0;
    Lanes one[STRIDE] = {{0}}, margin[STRIDE];
    for (int i = 0; i < count; i++) {
        const int h = order[i] & 0xffff;
        c->before[i] = h, c->high[i] = before->high[h], c->low[i] = before->low[h];
        if (i + 1 == count || order[i] >> 16 != order[i + 1] >> 16) c->ends[c->end_count++] = i + 1;
        one[i] = (Lanes){0} + 1;
    }
    showdown_values(c, one, margin);
    const int left = 50 - board_count;
    for (int i = 0; i < count; i++) {
        c->strength[i] = ((double)margin[i][0] / (left * (left - 1) / 2) + 1) / 2;
        const int number = hand_number(c->high[i], c->low[i]);
        c->group[i] = groups[board_count == 5 ? (int)margin[i][0] + MAX_MARGIN : number];
        if (c->group[i] < 0) return NO_GROUP;
    }
    return DONE;
}

/* Make `values` the average over suit changes that leave the board as it is. */
static void average_suits(const int64_t *suits, int64_t count, const Cards *c, float *values) {
    if (count < 2) return;
    float by_number[HANDS], total[HANDS] = {0};
    for (int h = 0; h < c->count; h++) by_number[hand_number(c->high[h], c->low[h])] = values[h];
    for (const int64_t *s = suits; s < suits + 4 * count; s += 4)
        for (int h = 0; h < c->count; h++) {
            const int a = (c->high[h] & ~3) + s[c->high[h] & 3];
            const int b = (c->low[h] & ~3) + s[c->low[h] & 3];
            total[h] += by_number[a > b ? hand_number(a, b) : hand_number(b, a)];
        }
    for (int h = 0; h < c->count; h++) values[h] = total[h] / count;
}

/* Betting. */

/* What a hand does where training never came: `rule_action` in strategy.py. */
static inline int64_t rule(const Job *job, const Row *row, double strength) {
    if (row->raise >= 0 && strength >= job->raise_from) return row->raise;
    return strength >= row->call_from ? 0 : 1;
}

/* Multiply by the chance that each hand takes this action. */
static void play(const Job *job, const Row *row, int64_t action, const Cards *c,
                 const float *restrict in, float *restrict out) {
    const float *shares = job->shares[row->player][row->street] +
                          (row->slot + action) * job->groups[row->street];
    int untrained = 0;
    for (int h = 0; h < c->count; h++) {
        const float share = shares[c->group[h]];
        untrained += share < 0;
        out[h] = share * in[h];
    }
    if (untrained)
        for (int h = 0; h < c->count; h++)
            if (shares[c->group[h]] < 0)
                out[h] = rule(job, row, c->strength[h]) == action ? in[h] : 0;
}

static int nobody(const float *reach, int count) {
    for (int h = 0; h < count; h++)
        if (reach[h] > 0) return 0;
    return 1;
}

/* Whether the betting goes on here on this street. Otherwise the hand ends here or the next street
   begins. */
static int goes_on(const Row *row, int64_t street) {
    return row->kind == ACTS && row->street == street;
}

/* Down the betting of one street: add the spots that follow those from `start` to `end`, and work
   out every `reach`. Returns the new end, or TOO_SMALL. */
static int64_t go_down(Work *w, const Cards *c, int64_t street, int64_t start, int64_t end) {
    const Job *job = w->job;
    for (int64_t i = start; i < end; i++) {
        Spot *spot = &w->spots[i];
        const Row *row = &job->rows[spot->row];
        if (!goes_on(row, street)) continue;
        if (!fits(w, end, row->count)) return TOO_SMALL;
        spot->child = end;
        for (int64_t a = 0; a < row->count; a++) {
            float *reach = spot->reach;
            if (row->player != job->me && row->count > 1) {
                reach = take(w);
                play(job, row, a, c, spot->reach, reach);
            }
            w->spots[end++] = (Spot){.row = row->child + a, .reach = reach, .values = take(w)};
        }
    }
    return end;
}

/* Value the finished hands among the spots, LANES of one kind at a time. */
static void finish_hands(Work *w, const Cards *c, int64_t start, int64_t end) {
    const Job *job = w->job;
    for (int64_t kind = FOLDED; kind <= SHOWDOWN; kind++) {
        Spot *together[LANES];
        float amounts[LANES];
        int waiting = 0;
        for (int64_t i = start; i < end; i++) {
            const Row *row = &job->rows[w->spots[i].row];
            if (row->kind == kind) {
                const int i_folded = kind == FOLDED && row->player == job->me;
                amounts[waiting] = i_folded ? -row->amount : row->amount;
                together[waiting++] = &w->spots[i];
            }
            if (waiting == LANES || (waiting && i + 1 == end)) {
                finish(c, kind, together, amounts, waiting);
                waiting = 0;
            }
        }
    }
}

/* Back up the betting of one street: what each hand wins at a spot, from what follows it. */
static void go_up(Work *w, const Cards *c, int64_t street, int64_t start, int64_t end) {
    const Job *job = w->job;
    const int perfect = street >= job->best_from;
    for (int64_t i = end; i-- > start;) {
        const Spot *spot = &w->spots[i];
        const Row *row = &job->rows[spot->row];
        if (!goes_on(row, street)) continue;
        float *restrict values = spot->values;
        const int i_choose = row->player == job->me && row->count > 1;
        for (int64_t a = 0; a < row->count; a++) {
            const float *restrict one = w->spots[spot->child + a].values;
            float mine[HANDS];
            if (i_choose && !perfect) {
                play(job, row, a, c, one, mine);
                one = mine;
            }
            if (!a) {
                memcpy(values, one, c->count * sizeof(float));
            } else if (i_choose && perfect) {
                for (int h = 0; h < c->count; h++)
                    values[h] = values[h] > one[h] ? values[h] : one[h];
            } else {
                for (int h = 0; h < c->count; h++) values[h] += one[h];
            }
        }
    }
}

static int deal(Work *w, const Cards *before, int64_t street, int64_t t, int64_t start,
                int64_t end);

/* Value `count` spots that begin a street on one board, together. On the river, `t` is the number
   of the turn card. */
static int walk(Work *w, const Cards *c, int64_t street, int64_t t, int64_t start, int64_t count) {
    const int64_t used = w->used;
    const int64_t end = go_down(w, c, street, start, start + count);
    if (end < 0) return TOO_SMALL;
    finish_hands(w, c, start, end);
    if (street < RIVER) {
        const int result = deal(w, c, street + 1, t, start, end);
        if (result != DONE) return result;
    }
    go_up(w, c, street, start, end);
    w->used = used;
    return DONE;
}

/* Deal turn card `t`, and get the river cards that can follow it ready. */
static int set_turn(Work *w, int64_t t) {
    const Job *job = w->job;
    int64_t board[5] = {job->flop[0], job->flop[1], job->flop[2], job->turns[t]};
    set_cards(&w->turn, &w->flop, board, 4, job->turn_groups + t * HANDS);
    for (int64_t r = job->river_starts[t]; r < job->river_starts[t + 1]; r++) {
        board[4] = job->rivers[r];
        if (set_cards(&w->rivers[r - job->river_starts[t]], &w->turn, board, 5,
                      job->river_groups) != DONE)
            return NO_GROUP;
    }
    return DONE;
}

/* Play the `count` spots that start at `first` after one card, and add what each hand wins to the
   spots they come from. `c` is the board with that card. */
static int play_card(Work *w, const Cards *c, int64_t street, int64_t t, float weight,
                     int64_t first, int64_t count) {
    Spot *const next = w->spots + first;
    for (int64_t j = 0; j < count; j++)
        for (int h = 0; h < c->count; h++)
            next[j].reach[h] = w->spots[next[j].from].reach[c->before[h]];
    const int result = walk(w, c, street, t, first, count);
    if (result != DONE) return result;
    for (int64_t j = 0; j < count; j++)
        for (int h = 0; h < c->count; h++)
            w->spots[next[j].from].values[c->before[h]] += weight * next[j].values[h];
    return DONE;
}

/* Play the spots after every turn card, or after every river card that can follow turn card `t`. */
static int play_cards(Work *w, int64_t street, int64_t t, int64_t first, int64_t count) {
    const Job *job = w->job;
    int result = DONE;
    if (street == TURN) {
        for (int64_t k = 0; k < job->turn_count && result == DONE; k++) {
            result = set_turn(w, k);
            if (result == DONE)
                result = play_card(w, &w->turn, TURN, k, job->turn_weights[k], first, count);
        }
    } else {
        const int64_t from = job->river_starts[t], to = job->river_starts[t + 1];
        for (int64_t k = from; k < to && result == DONE; k++)
            result = play_card(w, &w->rivers[k - from], RIVER, t, job->river_weights[k], first,
                               count);
    }
    return result;
}

/* Value the spots that begin the turn, or the river after turn card `t`, over all cards that can
   come. Those spots are among the ones from `start` to `end`, which are on board `before`. */
static int deal(Work *w, const Cards *before, int64_t street, int64_t t, int64_t start,
                int64_t end) {
    const Job *job = w->job;
    const int turn = street == TURN;
    const int64_t most = turn ? end - start : RIVER_BATCH;
    const int64_t suits_from = turn ? 0 : job->turn_suit_starts[t];
    const int64_t suit_count = turn ? job->flop_suit_count
                                    : job->turn_suit_starts[t + 1] - suits_from;
    const int64_t *suits = turn ? job->flop_suits : job->turn_suits + 4 * suits_from;
    Spot *const next = w->spots + end;
    for (int64_t i = start; i < end;) {
        const int64_t used = w->used;
        int64_t count = 0;
        for (; i < end && count < most; i++) {
            const Spot *spot = &w->spots[i];
            if (!goes_on(&job->rows[spot->row], street)) continue;
            memset(spot->values, 0, before->count * sizeof(float));
            if (nobody(spot->reach, before->count)) continue;
            if (!fits(w, end + count, 1)) return TOO_SMALL;
            next[count++] =
                (Spot){.row = spot->row, .from = i, .reach = take(w), .values = take(w)};
        }
        if (!count) continue;
        const int result = play_cards(w, street, t, end, count);
        if (result != DONE) return result;
        for (int64_t j = 0; j < count; j++)
            average_suits(suits, suit_count, before, w->spots[next[j].from].values);
        w->used = used;
    }
    return DONE;
}

/* The most spots that can be in use at once. `sizes` is working space, one for each row. */
EXPORT int64_t exact_spots(const Row *rows, int64_t row_count, const int64_t *starts,
                           int64_t start_count, int64_t *sizes) {
    int64_t flop = 0, turn = 0, river = 0;
    for (int64_t i = row_count; i-- > 0;) { /* children come after their parents */
        const Row *row = &rows[i];
        sizes[i] = 1;
        if (row->kind != ACTS || row->street < FLOP) continue;
        for (int64_t child = row->child; child < row->child + row->count; child++) {
            const int64_t street = rows[child].street;
            const int new_street = rows[child].kind == ACTS && street != row->street;
            sizes[i] += new_street ? 1 : sizes[child];
            if (new_street && street == TURN) turn += sizes[child];
            if (new_street && street == RIVER && sizes[child] > river) river = sizes[child];
        }
    }
    for (int64_t i = 0; i < start_count; i++) flop += sizes[starts[i]];
    return flop + turn + RIVER_BATCH * river;
}

/* How many bytes `exact_flop` needs to work in when that many spots are in use. */
EXPORT int64_t exact_space(int64_t spots) {
    return sizeof(Work) + spots * (sizeof(Spot) + 2 * STRIDE * sizeof(float));
}

/* Both `reach` and `values` have a row for each of the `starts`, with every hand by number.
   `spots` comes from `exact_spots` and `space` has the size from `exact_space`.
   Returns DONE, NO_GROUP if a hand has none, or TOO_SMALL if there is no room for all spots. */
EXPORT int exact_flop(const Job *job, const float *reach, float *values, int64_t spots,
                      void *space) {
    Work *w = space;
    w->job = job;
    w->used = 0;
    w->room = spots * 2 * STRIDE;
    w->spots = (Spot *)(w + 1);
    w->numbers = (float *)(w->spots + spots);
    int64_t same[HANDS];
    for (int h = 0; h < HANDS; h++) same[h] = h;
    every_hand(&w->every);
    set_cards(&w->flop, &w->every, job->flop, 3, same);
    if (!fits(w, 0, job->start_count)) return TOO_SMALL;
    for (int64_t i = 0; i < job->start_count; i++) {
        w->spots[i] = (Spot){.row = job->starts[i], .reach = take(w), .values = take(w)};
        for (int h = 0; h < w->flop.count; h++)
            w->spots[i].reach[h] = reach[i * HANDS + w->flop.before[h]];
    }
    const int result = walk(w, &w->flop, FLOP, 0, 0, job->start_count);
    if (result != DONE) return result;
    memset(values, 0, job->start_count * HANDS * sizeof *values);
    for (int64_t i = 0; i < job->start_count; i++)
        for (int h = 0; h < w->flop.count; h++)
            values[i * HANDS + w->flop.before[h]] = w->spots[i].values[h];
    return DONE;
}

/* The chance of each action, from how often training chose it. `sums` has a block for each
   situation, with a row for each of `all_groups` groups and a column for each action. In `out` the
   actions are the rows, and the columns are the `count` groups asked for. Training never came
   where a row is zero, and then the chances are -1. Returns 0 if a sum is negative. */
EXPORT int exact_shares(const int32_t *sums, int64_t all_groups, const int64_t *starts,
                        const int64_t *widths, int64_t situations, const int64_t *groups,
                        int64_t count, float *out) {
    for (int64_t n = 0; n < situations; n++) {
        const int32_t *block = sums + starts[n] * all_groups;
        for (int64_t i = 0; i < count; i++) {
            const int32_t *row = block + groups[i] * widths[n];
            int64_t total = 0;
            for (int64_t a = 0; a < widths[n]; a++) {
                if (row[a] < 0) return 0;
                total += row[a];
            }
            for (int64_t a = 0; a < widths[n]; a++)
                out[(starts[n] + a) * count + i] = total ? (double)row[a] / total : -1;
        }
    }
    return 1;
}

EXPORT int64_t exact_job_size(void) { return sizeof(Job); }

EXPORT int32_t exact_hand_value(const int64_t *cards, int64_t count) {
    return hand_value(cards, count);
}
