/* The number-heavy part of all_hands.py, which explains the method and prepares the tables.

   Each round has one board and one "learner", the player whose hands all learn, in all of their
   betting situations. The other player only answers with the strategy so far, and learns next time.
   Situations of similar shape lie side by side in the lanes of the processor's wide registers. A
   "spot" is up to LANES situations, and an "act" is one action in each of them. Situations without
   that action are in the last lanes, and their numbers are 0 there.

   For each hand we need its "reach", the chance that its player's own actions lead here with it.
   For the learner's hands we also need their "values", what they win on average, summed over the
   hands of the opponent in proportion to their reach. */

#ifdef __AVX512F__
#include <immintrin.h>
#endif

#include "../shared/_common.h"
#include "../shared/_hand_value.h"

/* Without wide registers, how functions pass such numbers may differ between compilers. Here they
   only pass them within this file. */
#pragma GCC diagnostic ignored "-Wpsabi"

#define LANES 16
#define MOST_ACTIONS 8
#define CLASSES 169        /* hands before the flop that differ by more than suits */
#define EVERY_HAND 1326
#define FLOP_HANDS 1176    /* hands that avoid a flop, a turn board and a full board */
#define TURN_HANDS 1128
#define HANDS 1081
#define MOST_ITEMS (4 * HANDS)
#define MAX_MARGIN 990     /* the hands an opponent can hold on the river */
#define BINS 16            /* steps of strength in the correction for luck */
#define MOST_GROUPS 65536  /* on the turn or river */
#define SOON 12            /* rows between asking for memory and using it */

/* What an act leads to. It can be several things, because lanes differ. */
enum { FOLDS = 1, SHOWS = 2, GOES_ON = 4, NEXT_STREET = 8 };
enum { PREFLOP, FLOP, TURN, RIVER, STREETS };

/* Clang would align them to 16 bytes, unlike GCC and all_hands.py. */
typedef float Lanes __attribute__((vector_size(4 * LANES), aligned(4 * LANES)));
typedef int32_t Places __attribute__((vector_size(4 * LANES), aligned(4 * LANES)));

/* The betting tree. These must match SPOT, ACT, LINK, BATCH, EARLY and `_Job` in all_hands.py. */
typedef struct {
    int32_t player, count, act; /* who acts, and the number of acts and the first of them */
    int32_t batch;
} Spot;
typedef struct {
    Lanes amount;         /* what the loser has put in, if the hand ends here */
    Lanes even;           /* one over the number of actions */
    int64_t first;        /* the actions before it in the tables of its street */
    int32_t width, kinds; /* how many lanes have it */
    int32_t child, links; /* the spot that follows, or else the first and the number of its links */
} Act;
/* Between an act and a batch of the next street. Lane i of the batch follows lane from[i] of the
   act where the mask is set, and `to` is the way back. */
typedef struct {
    Places from, mask, to, to_mask;
    int32_t act, spot, batch, pad[13];
} Link;
/* Up to LANES ways into a street: situations with a first spot, or hands that ended before it. */
typedef struct {
    Lanes amounts[2]; /* what each player wins, if the hand has ended: at a showdown, the winner */
    int32_t root;     /* the first spot, or one of these two */
    int32_t kids, kid_count, links, link_count, pad[11];
} Batch;
_Static_assert(sizeof(Act) == 192 && sizeof(Link) == 320 && sizeof(Batch) == 192, "all_hands.py");
enum { ALL_IN = -1, FOLDED = -2 };
/* A situation before the flop, or an end of that street. */
typedef struct {
    int32_t player, count, first, child;
    int32_t place; /* for an end: LANES times its batch on the flop, plus its lane; or else -1 */
} Early;
typedef struct {
    const Spot *spots;
    const Act *acts;
    const Batch *batches;
    const Link *links;
    const int32_t *act_links; /* links by act */
    float *regrets, *played;
    int64_t width, groups, spot_count, batch_count; /* width: the actions of all situations */
} Street;
typedef struct {
    Street street[STREETS];
    const Early *early;
    int64_t early_count;
    const uint16_t *preflop_groups;
    const int32_t *flop_groups, *flop_starts; /* each flop has its own groups, from its start on */
    const uint16_t *turn_groups, *river_groups;
    /* For a flop and a turn card: 32 times the board's number, plus the suit change that turns our
       cards into that board. */
    const uint32_t *turns;
    const uint8_t *suits, *flops;
    const uint16_t *ends;         /* how often a hand on a flop ends in each step of strength */
    const float *flop_chances;    /* how often a class gets a flop where it is in each step */
    const uint8_t *flop_steps;    /* the step of a hand on a flop */
    double fade;  /* what is left of the correction's memory after each round */
    double least; /* how much hands count for a group that never get to it */
    double below; /* what is left of a regret below zero after each update */
} Job;

typedef struct { Lanes all, by_card[52]; } Totals;
typedef struct { Lanes values[BINS], weights[BINS]; } Luck;

/* On the turn and river, a hand matters only by its strength in the end, its two groups and its
   two cards, which the opponent cannot hold. Hands with the same strength and groups are one kind.
   What a hand of kind k with the cards x and y wins is F[k] - G[x, k] - G[y, k] + E[k] times the
   opponent's reach with that very hand. So it is enough to know F and E for each kind, and G for
   each card and kind that occur together. The reach is only needed in sums over the same things.
   These numbers form one list of "items": F for all kinds, G for each card, and E for all kinds.
   In the list of a reach, the last part has the share that is left since the turn began. */
typedef struct {
    int kinds, tail, items;   /* tail: where the last part begins */
    int parts, part[54];      /* all kinds, and then each card, from weak to strong */
    int32_t before[MOST_ITEMS], upto[MOST_ITEMS]; /* the weaker and the not stronger ones in it */
    int32_t place[STREETS][MOST_ITEMS];           /* of the group on the turn and on the river */
    float number[MOST_ITEMS]; /* the hands in it, below zero for G, and none for E */
    int32_t kind_of[HANDS], items_of[HANDS][2];
} Kinds;

/* Hands are sorted from weak to strong. Those that the turn or river rules out follow, and last
   the ones that the flop rules out. */
typedef struct {
    int32_t ends[HANDS], end_count; /* where runs of equal hands end */
    uint8_t high[EVERY_HAND], low[EVERY_HAND];
    int32_t place[STREETS][EVERY_HAND]; /* of each hand's group among those here */
    int32_t groups[STREETS][EVERY_HAND + SOON], count[STREETS];
    uint8_t step[2][HANDS]; /* the strength on the flop, and in the end */
    float chances[HANDS][BINS]; /* how often each hand ends in each step, over all later cards */
    int flop;
} Board;

typedef Lanes Hands[EVERY_HAND];
typedef struct {
    const Lanes *reach[2];
    const Totals *totals; /* on the flop, if the learner acts: of the opponent's reach */
    Lanes *shares, *after[MOST_ACTIONS];
} State;
/* Where the values of a spot go: to the spot before it, or to the start of its street. */
typedef struct {
    Lanes *values;
    Lanes *worth;        /* if the learner acted there: what the act is worth, by group */
    const Lanes *shares; /* how often it was chosen, by group */
    int count, start;
} Target;
/* The start of a turn or river. */
typedef struct {
    Lanes *reach[2]; /* items */
    Lanes *part;     /* items: how much each counts for what the learner's groups learn */
    /* By kind, when the turn began: the opponent's reach, that of the learner's hand with most of
       it, and the sum of the products of both players' reach. */
    Lanes *first, *most, *both;
} Start;
typedef struct { float reach[2][CLASSES], shares[CLASSES][MOST_ACTIONS], values[HANDS]; } Place;
typedef struct {
    const Job *job;
    Luck *luck; /* two for each batch of the flop and turn */
    int learner;
    float weight[STREETS]; /* how much this board counts in the averages */
    Board board;
    Kinds kinds;
    Place *places;
    State *states[STREETS];
    Hands *in;                   /* two for each batch */
    Hands *flop_out, *turn_out;  /* values for each batch */
    Lanes **river_out;           /* and for those that follow one batch of the turn */
    Start start[STREETS];
    char *space;
    int64_t used;
} Work;

static void *take(Work *w, int64_t bytes) {
    void *p = w->space + w->used;
    w->used += (bytes + 63) & ~(int64_t)63;
    return p;
}
static Lanes *take_lanes(Work *w, int count) { return take(w, count * sizeof(Lanes)); }

INLINE Lanes same(float x) { return (Lanes){0} + x; }
INLINE Lanes choose(Places which, Lanes a, Lanes b) {
    return (Lanes)((which & (Places)a) | (~which & (Places)b));
}
INLINE Lanes above_zero(Lanes x) { return (Lanes)((Places)x & (x > 0)); }
INLINE Lanes larger(Lanes a, Lanes b) { return choose(a > b, a, b); }
INLINE Lanes move(Lanes x, Places from, Places mask) {
#ifdef __clang__
    Lanes y;
    for (int i = 0; i < LANES; i++) y[i] = x[from[i]];
#else
    const Lanes y = __builtin_shuffle(x, from);
#endif
    return (Lanes)((Places)y & mask);
}

/* The tables. An act has a row for each group, with a number for each lane that has the action. On
   the flop, everything about one flop lies together. */

INLINE float *rows_of(const Work *w, float *table, int s, const Act *a) {
    const Street *street = &w->job->street[s];
    if (s != FLOP) return table + a->first * street->groups;
    const int32_t *start = w->job->flop_starts + w->board.flop;
    return table + start[0] * street->width + a->first * (start[1] - start[0]);
}
INLINE Lanes read_row(const float *p, int width) {
#ifdef __AVX512F__
    return (Lanes)_mm512_maskz_loadu_ps((1u << width) - 1, p);
#else
    Lanes x = {0};
    memcpy(&x, p, width * sizeof(float));
    return x;
#endif
}
INLINE void write_row(float *p, int width, Lanes x) {
#ifdef __AVX512F__
    _mm512_mask_storeu_ps(p, (1u << width) - 1, (__m512)x);
#else
    memcpy(p, &x, width * sizeof(float));
#endif
}

/* How often each group takes each action: in proportion to its regrets above zero. */
static void set_shares(const Work *w, int s, const Spot *spot, Lanes *shares) {
    const Act *acts = w->job->street[s].acts + spot->act;
    const int count = spot->count, groups = w->board.count[s];
    const int32_t *group = w->board.groups[s];
    const float *rows[MOST_ACTIONS];
    for (int a = 0; a < count; a++) rows[a] = rows_of(w, w->job->street[s].regrets, s, &acts[a]);
    for (int g = 0; g < groups; g++, shares += count) {
        Lanes sum = {0};
        for (int a = 0; a < count; a++) {
            const int64_t width = acts[a].width;
            __builtin_prefetch(rows[a] + group[g + SOON] * width);
            shares[a] = above_zero(read_row(rows[a] + group[g] * width, width));
            sum += shares[a];
        }
        const Places some = sum > 0;
        const Lanes scale = 1 / choose(some, sum, same(1));
        for (int a = 0; a < count; a++) shares[a] = choose(some, shares[a] * scale, acts[a].even);
    }
}

/* Learning. An action's regret grows by how much better it was than what was played. Below zero it
   fades. `worth` is what each action won, and `own` the reach of each group. */
static void learn(const Work *w, int s, const Spot *spot, const Lanes *shares, const Lanes *worth,
                  const Lanes *own) {
    const Street *street = &w->job->street[s];
    const Act *acts = street->acts + spot->act;
    const int count = spot->count, groups = w->board.count[s];
    const int32_t *group = w->board.groups[s];
    const float weight = w->weight[s], below = w->job->below;
    float *rows[MOST_ACTIONS], *played[MOST_ACTIONS];
    for (int a = 0; a < count; a++) {
        rows[a] = rows_of(w, street->regrets, s, &acts[a]);
        played[a] = rows_of(w, street->played, s, &acts[a]);
    }
    for (int g = 0; g < groups; g++, shares += count, worth += count) {
        Lanes mean = {0};
        for (int a = 0; a < count; a++) mean += shares[a] * worth[a];
        for (int a = 0; a < count; a++) {
            const int64_t width = acts[a].width;
            __builtin_prefetch(rows[a] + group[g + SOON] * width, 1);
            float *p = rows[a] + group[g] * width;
            const Lanes regret = read_row(p, width) + (worth[a] - mean);
            write_row(p, width, choose(regret > 0, regret, regret * below));
        }
        for (int a = 0; a < count; a++) {
            const int64_t width = acts[a].width;
            __builtin_prefetch(played[a] + group[g + SOON] * width, 1);
            float *p = played[a] + group[g] * width;
            write_row(p, width, read_row(p, width) + weight * own[g] * shares[a]);
        }
    }
}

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

/* The flop, hand by hand. */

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

/* Hands on what the learner wins with number `i`, a hand or an item. */
INLINE void give(const Target *to, const Lanes *part, int i, int group, Lanes value) {
    if (to->worth) {
        const int n = group * to->count;
        to->worth[n] += part ? value * part[i] : value;
        to->values[i] += to->shares[n] * value;
    } else if (to->start)
        to->values[i] = value;
    else
        to->values[i] += value;
}

static void up_flop(Work *w, int number, const Target *to) {
    const Board *b = &w->board;
    const Street *street = &w->job->street[FLOP];
    const Spot *spot = &street->spots[number];
    const Act *acts = street->acts + spot->act;
    const State *st = &w->states[FLOP][number];
    const int32_t *place = b->place[FLOP];
    const int count = spot->count, me = spot->player, groups = b->count[FLOP];
    const int64_t used = w->used;
    Lanes *values = take_lanes(w, HANDS), *worth = NULL;
    memset(values, 0, HANDS * sizeof(Lanes));
    if (me == w->learner) {
        worth = take_lanes(w, groups * count);
        memset(worth, 0, groups * count * sizeof(Lanes));
    }
    for (int a = 0; a < count; a++) {
        const Target act = {values, worth ? worth + a : NULL, st->shares + a, count, 0};
        if (acts[a].kinds & FOLDS && worth) {
            const Lanes *theirs = st->reach[!me];
            for (int h = 0; h < HANDS; h++)
                give(&act, NULL, h, place[h], -acts[a].amount * against(b, st->totals, theirs, h));
        } else if (acts[a].kinds & FOLDS) {
            Totals t;
            Lanes *folded = take_lanes(w, HANDS);
            for (int h = 0; h < HANDS; h++)
                folded[h] = st->reach[me][h] * act.shares[place[h] * count];
            add_up(b, folded, HANDS, &t);
            for (int h = 0; h < HANDS; h++)
                give(&act, NULL, h, place[h], acts[a].amount * against(b, &t, folded, h));
        }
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
    if (worth) {
        Lanes *own = take_lanes(w, groups);
        memset(own, 0, groups * sizeof(Lanes));
        for (int h = 0; h < HANDS; h++) own[place[h]] += st->reach[me][h];
        learn(w, FLOP, spot, st->shares, worth, own);
    }
    w->used = used;
}

/* The turn and river, by kinds of hands. */

static void find_kinds(Work *w) {
    const Board *b = &w->board;
    Kinds *z = &w->kinds;
    /* Equal hands are of one kind if their groups are the same as well. */
    int32_t from[HANDS], to[HANDS]; /* for each kind: the first of its run, and the next run */
    int n = 0;
    for (int e = 0, start = 0; e < b->end_count; start = b->ends[e++]) {
        const int first = n;
        for (int h = start; h < b->ends[e]; h++) {
            const int turn = b->place[TURN][h], river = b->place[RIVER][h];
            int k = first;
            while (k < n && (z->place[TURN][k] != turn || z->place[RIVER][k] != river)) k++;
            if (k == n) {
                z->place[TURN][k] = turn;
                z->place[RIVER][k] = river;
                z->number[k] = 0;
                n++;
            }
            z->number[k]++;
            z->kind_of[h] = k;
        }
        for (int k = first; k < n; k++) from[k] = first, to[k] = n;
    }
    const int kinds = z->kinds = n;
    memcpy(z->before, from, kinds * sizeof *from);
    memcpy(z->upto, to, kinds * sizeof *to);
    z->part[0] = 0;
    z->parts = 1;
    int32_t with[52][51], count[52] = {0}, kind[MOST_ITEMS]; /* with: the hands with each card */
    for (int h = 0; h < HANDS; h++) {
        with[b->high[h]][count[b->high[h]]++] = h;
        with[b->low[h]][count[b->low[h]]++] = h;
    }
    for (int c = 0; c < 52; c++) {
        if (!count[c]) continue;
        const int first = z->part[z->parts++] = n;
        for (int i = 0; i < count[c];) {
            const int run = from[z->kind_of[with[c][i]]], start = n;
            for (; i < count[c] && from[z->kind_of[with[c][i]]] == run; i++) {
                const int h = with[c][i], k = z->kind_of[h];
                int item = start;
                while (item < n && kind[item] != k) item++;
                if (item == n) {
                    kind[n] = k;
                    z->number[n++] = 0;
                }
                z->number[item]--;
                z->items_of[h][b->low[h] == c] = item;
            }
            for (int item = start; item < n; item++)
                z->before[item] = start - first, z->upto[item] = n - first;
        }
    }
    z->part[z->parts] = z->tail = n;
    for (int k = 0; k < kinds; k++) {
        kind[n] = k;
        z->number[n++] = 0;
    }
    z->items = n;
    for (int s = TURN; s <= RIVER; s++)
        for (int i = kinds; i < n; i++) z->place[s][i] = z->place[s][kind[i]];
}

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

/* Back up from a spot: what the learner wins, and learning. On the river the way down is part of
   this, so we get the reach of the learner and of the opponent. If `last` is given, the opponent's
   still has to be multiplied by its shares. */
static void up_kinds(Work *w, int s, int number, const Lanes *ours, const Lanes *theirs,
                     const Target *last, const Target *to) {
    const Kinds *z = &w->kinds;
    const Street *street = &w->job->street[s];
    const Spot *spot = &street->spots[number];
    const Act *acts = street->acts + spot->act;
    const int32_t *place = z->place[s];
    const int count = spot->count, groups = w->board.count[s], learns = spot->player == w->learner;
    const int64_t used = w->used;
    int kinds = 0;
    for (int a = 0; a < count; a++) kinds |= acts[a].kinds;
    Lanes *shares, *values = NULL, *worth = NULL;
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
            Lanes *after = take_lanes(w, z->items);
            for (int i = 0; i < z->items; i++)
                after[i] = theirs[i] * last->shares[place[i] * last->count];
            theirs = after;
            last = NULL;
        }
    }
    if (learns) {
        worth = take_lanes(w, groups * count);
        memset(worth, 0, groups * count * sizeof(Lanes));
    }
    if (kinds & (GOES_ON | NEXT_STREET)) {
        values = take_lanes(w, z->items);
        memset(values, 0, z->items * sizeof(Lanes));
    }
    for (int a = 0; a < count; a++) {
        const Target act = {values, learns ? worth + a : NULL, shares + a, count, 0};
        if (acts[a].kinds & NEXT_STREET)
            for (int n = 0; n < acts[a].links; n++) {
                const Link *l = &street[1].links[street->act_links[acts[a].child + n]];
                const Lanes *out = w->river_out[l->batch - street->batches[spot->batch].kids];
                for (int i = 0; i < z->items; i++)
                    give(&act, w->start[s].part, i, place[i], move(out[i], l->to, l->to_mask));
            }
        if (!(acts[a].kinds & GOES_ON)) continue;
        if (learns && s == RIVER) { /* from here on, only the sums over groups need our reach */
            Lanes *after = take_lanes(w, z->kinds);
            for (int k = 0; k < z->kinds; k++) after[k] = ours[k] * act.shares[place[k] * count];
            up_kinds(w, s, acts[a].child, after, theirs, NULL, &act);
        } else
            up_kinds(w, s, acts[a].child, ours, theirs, learns ? NULL : &act, &act);
    }
    /* The compiler makes a fast version of each. */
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
    if (learns) {
        Lanes *own = take_lanes(w, groups);
        memset(own, 0, groups * sizeof(Lanes));
        for (int k = 0; k < z->kinds; k++) own[place[k]] += ours[k];
        learn(w, s, spot, shares, worth, own);
    }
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

/* The next functions have values by hand, and `in` is the reach. */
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

/* Before the flop there is only one situation of each kind, and hands of one class play alike. So
   this part has plain numbers, and only the ends of the street lie side by side. */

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
        float worth[CLASSES][MOST_ACTIONS] = {{0}}, own[CLASSES] = {0};
        memset(here->values, 0, sizeof here->values);
        for (int a = 0; a < e->count; a++) {
            const float *values = w->places[e->child + a].values;
            for (int h = 0; h < HANDS; h++) {
                worth[class[h]][a] += values[h];
                here->values[h] += learns ? here->shares[class[h]][a] * values[h] : values[h];
            }
        }
        if (!learns) continue;
        for (int h = 0; h < HANDS; h++) own[class[h]] += here->reach[w->learner][class[h]];
        float *regrets = job->street[PREFLOP].regrets + e->first * CLASSES;
        float *played = job->street[PREFLOP].played + e->first * CLASSES;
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
}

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

/* Boards. */

/* The number of a hand among those that avoid the first `count` cards of a board. */
static inline int hand_number(int a, int b, const uint8_t *board, int count) {
    int x = a, y = b;
    for (int i = 0; i < count; i++) x -= board[i] < a, y -= board[i] < b;
    return x > y ? x * (x - 1) / 2 + y : y * (y - 1) / 2 + x;
}

/* Sorts the hands that avoid five cards from weak to strong. The last two bytes of each are its
   cards. Neighbours among equal hands seldom share a card, because their sums would have to wait
   for each other. */
static void sort_hands(const uint8_t *board, int64_t *order) {
    int64_t cards[7];
    uint64_t used = 0;
    int n = 0;
    for (int i = 0; i < 5; i++) cards[i] = board[i], used |= (uint64_t)1 << board[i];
    for (int high = 1; high < 52; high++)
        for (int low = 0; low < high && !(used >> high & 1); low++) {
            if (used >> low & 1) continue;
            cards[5] = high;
            cards[6] = low;
            order[n++] = (int64_t)hand_value(cards, 7) << 24 | ((high - low) & 3) << 22 |
                         (high >> 2) << 18 | (high & 3) << 16 | high << 8 | low;
        }
    qsort(order, n, sizeof *order, by_size);
}

/* For sorted hands: the opponent's hands that each one beats, minus those that beat it. Also where
   runs of equal hands end, and returns how many runs there are. */
static int margins(const int64_t *order, int32_t *ends, int32_t *margin) {
    int all[52] = {0}, weaker[52] = {0}, count = 0;
    for (int h = 0; h < HANDS; h++) all[order[h] >> 8 & 255]++, all[order[h] & 255]++;
    for (int start = 0, end; start < HANDS; start = end) {
        int equal[52] = {0};
        for (end = start; end < HANDS && order[end] >> 24 == order[start] >> 24; end++)
            equal[order[end] >> 8 & 255]++, equal[order[end] & 255]++;
        ends[count++] = end;
        for (int h = start; h < end; h++) {
            margin[h] = start - (HANDS - end);
            for (int shift = 0; shift <= 8; shift += 8) {
                const int c = order[h] >> shift & 255;
                margin[h] -= weaker[c] - (all[c] - weaker[c] - equal[c]);
            }
        }
        for (int c = 0; c < 52; c++) weaker[c] += equal[c];
    }
    return count;
}

/* The step of strength of a margin. */
static inline int step_of(int margin) {
    return (margin + MAX_MARGIN) * BINS / (2 * MAX_MARGIN + 1);
}

/* Lists the groups on this board in order, and gives each hand the place of its own. */
static void find_groups(Board *b, int s, int hands, const uint16_t *group) {
    uint64_t seen[MOST_GROUPS / 64] = {0};
    int first[MOST_GROUPS / 64], n = 0;
    for (int h = 0; h < hands; h++) seen[group[h] >> 6] |= (uint64_t)1 << (group[h] & 63);
    for (int i = 0; i < MOST_GROUPS / 64; i++) {
        first[i] = n;
        for (uint64_t left = seen[i]; left; left &= left - 1)
            b->groups[s][n++] = 64 * i + __builtin_ctzll(left);
    }
    b->count[s] = n;
    for (int i = 0; i < SOON; i++) b->groups[s][n + i] = b->groups[s][n - 1]; /* to look ahead */
    for (int h = 0; h < hands; h++) {
        const uint64_t below = ((uint64_t)1 << (group[h] & 63)) - 1;
        b->place[s][h] = first[group[h] >> 6] + __builtin_popcountll(seen[group[h] >> 6] & below);
    }
}

static void set_board(Work *w, int flop, int turn, int river) {
    const Job *job = w->job;
    Board *b = &w->board;
    const uint8_t *f = job->flops + 3 * flop, board[5] = {f[0], f[1], f[2], turn, river};
    int64_t order[HANDS];
    int32_t margin[HANDS];
    int32_t number[FLOP_HANDS]; /* of each hand among those of all flops */
    uint16_t group[FLOP_HANDS];
    b->flop = flop;
    sort_hands(board, order);
    b->end_count = margins(order, b->ends, margin);
    int n = 0;
    for (; n < HANDS; n++) b->high[n] = order[n] >> 8, b->low[n] = order[n];
    for (int part = 0; part < 2; part++)
        for (int high = 1; high < 52; high++)
            for (int low = 0; low < high; low++) {
                int on_flop = 0, later = 0;
                for (int i = 0; i < 5; i++) {
                    const int here = board[i] == high || board[i] == low;
                    if (i < 3) on_flop |= here; else later |= here;
                }
                if (part ? !on_flop : on_flop || !later) continue;
                b->high[n] = high;
                b->low[n++] = low;
            }

    for (int h = 0; h < EVERY_HAND; h++)
        b->place[PREFLOP][h] = job->preflop_groups[hand_number(b->high[h], b->low[h], board, 0)];
    for (int h = 0; h < FLOP_HANDS; h++) {
        number[h] = flop * FLOP_HANDS + hand_number(b->high[h], b->low[h], board, 3);
        group[h] = job->flop_groups[number[h]] - job->flop_starts[flop];
    }
    find_groups(b, FLOP, FLOP_HANDS, group);

    const uint32_t change = job->turns[flop * 52 + turn];
    const uint8_t *suits = job->suits + 4 * (change & 31);
    uint8_t there[4];
#define CHANGE(card) (((card) & ~3) | suits[(card) & 3])
    for (int i = 0; i < 4; i++) there[i] = CHANGE(board[i]);
    for (int h = 0; h < HANDS; h++)
        group[h] = job->turn_groups[(int64_t)(change >> 5) * TURN_HANDS +
                                    hand_number(CHANGE(b->high[h]), CHANGE(b->low[h]), there, 4)];
    find_groups(b, TURN, HANDS, group);
    for (int h = 0; h < HANDS; h++) group[h] = job->river_groups[margin[h] + MAX_MARGIN];
    find_groups(b, RIVER, HANDS, group);
    for (int h = 0; h < HANDS; h++) {
        b->step[PREFLOP][h] = job->flop_steps[number[h]];
        b->step[FLOP][h] = step_of(margin[h]);
        const uint16_t *ends = job->ends + (int64_t)number[h] * BINS;
        for (int i = 0; i < BINS; i++) b->chances[h][i] = ends[i] * (1.f / HANDS);
    }
}

/* Running. */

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

/* Number the margins, plus MAX_MARGIN, that come up on these boards, in the order of the hands there.
   `groups` has a place for each, with -1 so far. Returns how many have a number by now. */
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
