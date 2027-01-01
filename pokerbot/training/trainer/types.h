/* The numbers that the trainer works with: what all_hands.py hands over, and the space of one
   thread. */

#ifndef POKERBOT_TRAINER_TYPES_H
#define POKERBOT_TRAINER_TYPES_H

#include "../../shared/_common.h"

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

/* Clang would align them to 16 bytes, unlike GCC and c_trainer.py. */
typedef float Lanes __attribute__((vector_size(4 * LANES), aligned(4 * LANES)));
typedef int32_t Places __attribute__((vector_size(4 * LANES), aligned(4 * LANES)));

/* The betting tree. These must match SPOT, ACT, LINK, BATCH, EARLY and `Job` in
   c_trainer.py. */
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
_Static_assert(sizeof(Act) == 192 && sizeof(Link) == 320 && sizeof(Batch) == 192, "c_trainer.py");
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

/* A sum over hands, and over those with each card. */
typedef struct { Lanes all, by_card[52]; } Totals;
/* What the hands that end in each step of strength won in the rounds before. See `remove_luck`. */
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
/* A spot on the way down: how often each hand or item gets there, by player, how often each group
   takes each act, and what is left of the reach of the player who acts after each of them. */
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
/* A situation before the flop. */
typedef struct { float reach[2][CLASSES], shares[CLASSES][MOST_ACTIONS], values[HANDS]; } Place;
/* Everything that one thread works with. */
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

/* A part of the thread's space. Setting `used` back to what it was gives it free again. */
static void *take(Work *w, int64_t bytes) {
    void *p = w->space + w->used;
    w->used += (bytes + 63) & ~(int64_t)63;
    return p;
}
static Lanes *take_lanes(Work *w, int count) { return take(w, count * sizeof(Lanes)); }
static Lanes *take_zeros(Work *w, int count) {
    return memset(take_lanes(w, count), 0, count * sizeof(Lanes));
}

#endif
