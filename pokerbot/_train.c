/* The number-heavy part of train.py, which explains the method and prepares the tables.

   Many deals are worked on side by side. Almost all of the time goes into waiting for memory, so
   each row of regrets is asked for as soon as we know that it is needed, and used much later. */

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "_hand_value.h"

#define EXPORT __attribute__((visibility("default")))
#define MOST_ACTIONS 8
#define CYCLE 40              /* one deal in this many also counts for the average strategy */
#define CLOSE 2000            /* regret, in small blinds, that still makes an action worth trying */
#define LARGEST 2000000000    /* for regrets before the flop and for the averages */
#define FLOP_HANDS 1176       /* hands that avoid a flop, and a turn board */
#define TURN_HANDS 1128
#define RANKS 13
#define FLUSH_HANDS 351       /* pairs of 26 kinds of card, and of 13 ranks */
#define PLAIN_HANDS 91
#define PLAIN_BOARDS 6188     /* ways to pick five ranks */
#define RIVER_HANDS 1081
#define MAX_MARGIN 990        /* the hands an opponent can hold on the river */

enum { ACTS, FOLDED, SHOWDOWN };
enum { PREFLOP, FLOP, TURN, RIVER, STREETS };

/* One betting situation. It must match `NODE` in train.py. */
typedef struct {
    int64_t first;  /* where it begins in the tables of its street and player */
    int32_t child;  /* the situation after the first action; the others follow it */
    int32_t amount; /* what the loser has put in */
    uint8_t kind, street;
    uint8_t player; /* who acts, or who folded */
    uint8_t count;
} Node;

/* Everything that all threads share. It must match `_Job` in train.py. */
typedef struct {
    const Node *nodes;
    int64_t most_visits; /* the most situations that one deal can take one player to */
    int64_t side_by_side;
    /* By player and street, with a row for each group of cards in each situation: the regrets,
       which are how much worse each action was than the best one, and how often it was played. */
    void *regrets[2][STREETS];
    int32_t *played[2][STREETS];
    /* The group of each hand. */
    const uint16_t *preflop_groups, *turn_groups, *river_groups;
    const int32_t *flop_groups;
    /* For three cards from high to low, and for a flop's number and one more card: the number of
       the board, times 32, plus the suit change that turns ours into the trainer's. */
    const uint32_t *flops, *turns;
    const uint8_t *suits; /* the suit changes, four numbers each */
    /* Flop regrets take one byte and later ones two, which stand for these amounts. */
    const uint32_t *byte_amounts, *short_amounts;
    const uint8_t *byte_below; /* for each amount, the last code that is not above it */
} Job;

typedef struct {
    int32_t group[2][STREETS];
    int32_t winner;     /* 1 if player 0 has the better hand, -1 if player 1 has it */
    uint8_t try_all;    /* a bit for each street where every action is tried */
    uint8_t averages;
    int64_t place[2][3]; /* where the groups after the flop, turn and river are */
} Deal;

/* A situation that a deal has come to. */
typedef struct {
    const Node *node;
    void *regrets;
    int32_t deal, parent; /* the visit that needs our value, or -1 */
    int32_t values[MOST_ACTIONS];
    uint8_t action; /* which of the parent's */
    uint8_t best, learns;
} Visit;

typedef struct {
    const Job *job;
    uint64_t random[2];
    Deal *deals;
    Visit *visits;
} Worker;

/* Random numbers: xorshift128+. */

static inline uint64_t next_random(Worker *w) {
    uint64_t a = w->random[0];
    const uint64_t b = w->random[1];
    w->random[0] = b;
    a ^= a << 23;
    w->random[1] = a ^ b ^ a >> 17 ^ b >> 26;
    return w->random[1] + b;
}

static inline uint32_t random_below(Worker *w, uint32_t limit) {
    return (next_random(w) >> 32) * limit >> 32;
}

static void set_seed(Worker *w, uint64_t seed) {
    for (int i = 0; i < 2; i++) { /* splitmix64 */
        uint64_t z = seed += 0x9E3779B97F4A7C15u;
        z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9u;
        z = (z ^ z >> 27) * 0x94D049BB133111EBu;
        w->random[i] = z ^ z >> 31;
    }
}

/* Cards. */

static inline int64_t pair_number(int64_t a, int64_t b) { /* of different ones */
    return a > b ? a * (a - 1) / 2 + b : b * (b - 1) / 2 + a;
}

static inline int64_t any_pair_number(int64_t a, int64_t b) { /* may be the same */
    return a > b ? a * (a + 1) / 2 + b : b * (b + 1) / 2 + a;
}

/* `hand_number` in trained.py. */
static inline int64_t hand_number(int a, int b, const uint8_t *board, int count) {
    int x = a, y = b;
    for (int i = 0; i < count; i++) x -= board[i] < a, y -= board[i] < b;
    return pair_number(x, y);
}

static inline int rename_suit(int card, const uint8_t *suits) {
    return (card & ~3) | suits[card & 3];
}

/* On the river, only ranks matter unless three board cards share a suit, and then only that suit
   does. So few kinds of board exist, and the table for them is small. Boards without such a suit
   come first, then those with one, by the set of its ranks. */
static int32_t flush_starts[1 << RANKS];
static int32_t river_boards;

static void number_flush_boards(void) {
    static const int others[] = {RANKS * (RANKS + 1) / 2, RANKS, 1}; /* the board's other cards */
    river_boards = 0;
    for (int ranks = 0; ranks < 1 << RANKS; ranks++) {
        const int count = __builtin_popcount(ranks);
        if (count < 3 || count > 5) continue;
        flush_starts[ranks] = river_boards;
        river_boards += others[count - 3];
    }
}

/* The start of a river board in the table. `flush` becomes the suit that matters, or 4. */
static inline int64_t river_board(const uint8_t *board, int *flush) {
    int ranks[4] = {0}, counts[4] = {0};
    for (int i = 0; i < 5; i++) {
        ranks[board[i] & 3] |= 1 << (board[i] >> 2);
        counts[board[i] & 3]++;
    }
    *flush = 4;
    for (int s = 0; s < 4; s++)
        if (counts[s] >= 3) *flush = s;
    if (*flush < 4) {
        int others[2] = {0}, count = 0;
        for (int i = 0; i < 5; i++)
            if ((board[i] & 3) != *flush) others[count++] = board[i] >> 2;
        const int64_t rest = count == 2 ? any_pair_number(others[0], others[1]) : others[0];
        return PLAIN_BOARDS * PLAIN_HANDS + (flush_starts[ranks[*flush]] + rest) * FLUSH_HANDS;
    }
    int64_t r[5];
    for (int i = 0; i < 5; i++) { /* sorted, from high to low */
        int64_t rank = board[i] >> 2;
        for (int j = 0; j < i; j++)
            if (r[j] < rank) {
                const int64_t lower = r[j];
                r[j] = rank;
                rank = lower;
            }
        r[i] = rank;
    }
    const int64_t a = r[0] + 4, b = r[1] + 3, c = r[2] + 2, d = r[3] + 1;
    return PLAIN_HANDS * (a * (a - 1) * (a - 2) * (a - 3) * (a - 4) / 120 +
                          b * (b - 1) * (b - 2) * (b - 3) / 24 + c * (c - 1) * (c - 2) / 6 +
                          d * (d - 1) / 2 + r[4]);
}

static inline int64_t river_hand(int a, int b, int flush) {
    int x = a >> 2, y = b >> 2;
    if (flush < 4) x += RANKS * ((a & 3) == flush), y += RANKS * ((b & 3) == flush);
    return any_pair_number(x, y);
}

typedef struct {
    int32_t value, a, b;
} Holding;

static int by_value(const void *a, const void *b) {
    const int32_t x = ((const Holding *)a)->value, y = ((const Holding *)b)->value;
    return (x > y) - (x < y);
}

/* Fill in one board: for each hand, those it beats minus those that beat it, plus MAX_MARGIN. */
static void set_margins(const uint8_t *board, uint16_t *table) {
    Holding hands[RIVER_HANDS];
    int count = 0, flush;
    int64_t cards[7];
    for (int i = 0; i < 5; i++) cards[i] = board[i];
    for (int a = 1; a < 52; a++)
        for (int b = 0; b < a; b++) {
            int possible = 1;
            for (int i = 0; i < 5; i++) possible &= board[i] != a && board[i] != b;
            if (!possible) continue;
            cards[5] = a, cards[6] = b;
            hands[count++] = (Holding){hand_value(cards, 7), a, b};
        }
    qsort(hands, count, sizeof *hands, by_value);
    /* Hands that share a card with mine do not count, so keep the numbers for each card too. */
    int weaker_by_card[52] = {0}, by_card[52] = {0};
    for (int i = 0; i < count; i++) by_card[hands[i].a]++, by_card[hands[i].b]++;
    uint16_t *row = table + river_board(board, &flush);
    for (int start = 0, end; start < count; start = end) {
        int level_by_card[52] = {0};
        for (end = start; end < count && hands[end].value == hands[start].value; end++)
            level_by_card[hands[end].a]++, level_by_card[hands[end].b]++;
        for (int i = start; i < end; i++) {
            int margin = start - (count - end);
            for (int j = 0; j < 2; j++) {
                const int card = j ? hands[i].a : hands[i].b;
                const int weaker = weaker_by_card[card];
                margin -= weaker - (by_card[card] - weaker - level_by_card[card]);
            }
            row[river_hand(hands[i].a, hands[i].b, flush)] = margin + MAX_MARGIN;
        }
        for (int card = 0; card < 52; card++) weaker_by_card[card] += level_by_card[card];
    }
}

EXPORT int64_t train_river_size(void) {
    number_flush_boards();
    return PLAIN_BOARDS * PLAIN_HANDS + (int64_t)river_boards * FLUSH_HANDS;
}

/* Fill in the whole river table, with one board for each kind. Unused places stay as they are. */
EXPORT void train_river_margins(uint16_t *table) {
    uint8_t board[5];
    for (int a = 0; a < RANKS; a++)
        for (int b = 0; b <= a; b++)
            for (int c = 0; c <= b; c++)
                for (int d = 0; d <= c; d++)
                    for (int e = 0; e <= d; e++) {
                        const int ranks[] = {a, b, c, d, e};
                        for (int i = 0; i < 5; i++) board[i] = 4 * ranks[i] + i % 4;
                        if (a != e) set_margins(board, table);
                    }
    for (int ranks = 0; ranks < 1 << RANKS; ranks++) {
        const int count = __builtin_popcount(ranks);
        if (count < 3 || count > 5) continue;
        int n = 0;
        for (int rank = 0; rank < RANKS; rank++)
            if (ranks >> rank & 1) board[n++] = 4 * rank;
        for (int a = 0; a < (count < 5 ? RANKS : 1); a++)
            for (int b = 0; b <= (count < 4 ? a : 0); b++) {
                if (count < 5) board[count] = 4 * a + 1;
                if (count < 4) board[4] = 4 * b + 2;
                set_margins(board, table);
            }
    }
}

/* Number the river groups that these boards add, in the order in which their hands come up.
   `groups` has a place for each margin, -1 so far. Returns how many have a number by now. */
EXPORT int64_t train_number_rivers(const uint16_t *table, const uint8_t *boards, int64_t count,
                                   int64_t known, int32_t *groups) {
    for (const uint8_t *board = boards; board < boards + 5 * count; board += 5) {
        int flush;
        const uint16_t *row = table + river_board(board, &flush);
        uint64_t used = 0;
        for (int i = 0; i < 5; i++) used |= (uint64_t)1 << board[i];
        for (int a = 1; a < 52; a++)
            for (int b = 0; b < a && !(used >> a & 1); b++) {
                if (used >> b & 1) continue;
                int32_t *group = &groups[row[river_hand(a, b, flush)]];
                if (*group < 0) *group = known++;
            }
    }
    return known;
}

/* Work out where the groups of both hands are, and ask for that memory. The first four cards are
   the hands, player 0's first, and then comes the board. */
static void look_up(const Job *job, const uint8_t *cards, Deal *deal) {
    uint8_t board[4], turn_board[4];
    int high = cards[4], middle = cards[5], low = cards[6], swap;
    if (high < middle) swap = high, high = middle, middle = swap;
    if (middle < low) swap = middle, middle = low, low = swap;
    if (high < middle) swap = high, high = middle, middle = swap;
    const uint32_t flop = job->flops[(high * 52 + middle) * 52 + low];
    const uint8_t *suits = job->suits + 4 * (flop & 31);
    board[0] = rename_suit(high, suits);
    board[1] = rename_suit(middle, suits);
    board[2] = rename_suit(low, suits);
    board[3] = rename_suit(cards[7], suits);
    const uint32_t turn = job->turns[(flop >> 5) * 52 + board[3]];
    const uint8_t *more_suits = job->suits + 4 * (turn & 31);
    for (int i = 0; i < 4; i++) turn_board[i] = rename_suit(board[i], more_suits);
    int flush;
    const int64_t river = river_board(cards + 4, &flush);
    int64_t seven[7];
    int32_t strength[2];
    for (int i = 0; i < 5; i++) seven[i] = cards[4 + i];
    for (int p = 0; p < 2; p++) {
        const int a = seven[5] = cards[2 * p], b = seven[6] = cards[2 * p + 1];
        strength[p] = hand_value(seven, 7);
        deal->group[p][PREFLOP] = job->preflop_groups[pair_number(a, b)];
        const int c = rename_suit(a, suits), d = rename_suit(b, suits);
        deal->place[p][0] = (int64_t)(flop >> 5) * FLOP_HANDS + hand_number(c, d, board, 3);
        const int e = rename_suit(c, more_suits), f = rename_suit(d, more_suits);
        deal->place[p][1] = (int64_t)(turn >> 5) * TURN_HANDS + hand_number(e, f, turn_board, 4);
        deal->place[p][2] = river + river_hand(a, b, flush);
        __builtin_prefetch(job->flop_groups + deal->place[p][0]);
        __builtin_prefetch(job->turn_groups + deal->place[p][1]);
        __builtin_prefetch(job->river_groups + deal->place[p][2]);
    }
    deal->winner = (strength[0] > strength[1]) - (strength[0] < strength[1]);
}

static void set_groups(const Job *job, Deal *deal) {
    for (int p = 0; p < 2; p++) {
        deal->group[p][FLOP] = job->flop_groups[deal->place[p][0]];
        deal->group[p][TURN] = job->turn_groups[deal->place[p][1]];
        deal->group[p][RIVER] = job->river_groups[deal->place[p][2]];
    }
}

static void draw_cards(Worker *w, uint8_t *cards) {
    uint64_t used = 0;
    for (int i = 0; i < 9; i++) {
        uint32_t card;
        do card = random_below(w, 52);
        while (used >> card & 1);
        used |= (uint64_t)1 << card;
        cards[i] = card;
    }
}

/* Regrets. */

static inline uint32_t to_byte(Worker *w, uint32_t amount) {
    const uint32_t *amounts = w->job->byte_amounts;
    if (amount >= amounts[255]) return 255;
    const uint32_t code = w->job->byte_below[amount], rest = amount - amounts[code];
    return code + (rest && random_below(w, amounts[code + 1] - amounts[code]) < rest);
}

static inline uint32_t to_short(Worker *w, uint32_t amount) {
    if (amount < 32768) return amount;
    const uint32_t *amounts = w->job->short_amounts;
    if (amount >= amounts[65535]) return 65535;
    /* The first code with each larger step. */
    const uint32_t start = amount < amounts[40961]   ? 32768
                           : amount < amounts[49154] ? 40961
                           : amount < amounts[57347] ? 49154
                                                     : 57347;
    const uint32_t step = amounts[start + 1] - amounts[start];
    const uint32_t more = amount - amounts[start], rest = more % step;
    return start + more / step + (rest && random_below(w, step) < rest);
}

static inline void read_codes(const Visit *visit, uint32_t *codes) {
    const Node *node = visit->node;
    for (int a = 0; a < node->count; a++)
        codes[a] = node->street == PREFLOP ? ((const uint32_t *)visit->regrets)[a]
                   : node->street == FLOP  ? ((const uint8_t *)visit->regrets)[a]
                                           : ((const uint16_t *)visit->regrets)[a];
}

static inline uint32_t to_amount(const Job *job, int street, uint32_t code) {
    return street == PREFLOP ? code
           : street == FLOP  ? job->byte_amounts[code]
                             : job->short_amounts[code];
}

/* One player learns from all deals at once: first down the betting, then back up. */

static inline void give(Worker *w, int32_t parent, int action, int32_t value) {
    if (parent >= 0) w->visits[parent].values[action] = value;
}

/* Go to a situation. If the hand is over there, its result goes to the parent. */
static inline void go(Worker *w, int64_t *end, int32_t number, int32_t deal_number, int32_t parent,
                      int action, int me) {
    const Job *job = w->job;
    const Node *node = &job->nodes[number];
    const Deal *deal = &w->deals[deal_number];
    if (node->kind != ACTS) {
        const int won = node->kind == FOLDED ? (node->player == me ? -1 : 1)
                                             : (me ? -deal->winner : deal->winner);
        give(w, parent, action, won * node->amount);
        return;
    }
    static const int sizes[] = {4, 1, 2, 2};
    char *row = (char *)job->regrets[node->player][node->street] +
                sizes[node->street] *
                    (node->first + (int64_t)deal->group[node->player][node->street] * node->count);
    __builtin_prefetch(row);
    w->visits[(*end)++] = (Visit){
        .node = node, .regrets = row, .deal = deal_number, .parent = parent, .action = action};
}

static void learn(Worker *w, int me) {
    const Job *job = w->job;
    int64_t end = 0;
    for (int64_t i = 0; i < job->side_by_side; i++) go(w, &end, 0, i, -1, 0, me);
    for (int64_t i = 0; i < end; i++) {
        Visit *visit = &w->visits[i];
        const Node *node = visit->node;
        const Deal *deal = &w->deals[visit->deal];
        uint32_t codes[MOST_ACTIONS];
        read_codes(visit, codes);
        int best = 0;
        if (node->player != me) { /* always plays the first action without regret */
            while (best < node->count && codes[best]) best++;
            best %= node->count;
            if (deal->averages) {
                int32_t *played = job->played[node->player][node->street] + node->first +
                                  (int64_t)deal->group[node->player][node->street] * node->count;
                if (++played[best] > LARGEST)
                    for (int a = 0; a < node->count; a++) played[a] /= 2;
            }
        } else {
            uint32_t next = UINT32_MAX;
            for (int a = 1; a < node->count; a++) {
                const uint32_t lower = codes[a] < codes[best] ? codes[best] : codes[a];
                if (lower < next) next = lower;
                if (codes[a] < codes[best]) best = a;
            }
            visit->best = best;
            visit->learns = (deal->try_all >> node->street & 1) ||
                            to_amount(job, node->street, next) -
                                    to_amount(job, node->street, codes[best]) < CLOSE;
        }
        if (visit->learns)
            for (int a = 0; a < node->count; a++)
                go(w, &end, node->child + a, visit->deal, i, a, me);
        else
            go(w, &end, node->child + best, visit->deal, visit->parent, visit->action, me);
    }
    for (int64_t i = end; i-- > 0;) {
        const Visit *visit = &w->visits[i];
        if (!visit->learns) continue;
        const Node *node = visit->node;
        const int street = node->street;
        uint32_t codes[MOST_ACTIONS];
        int32_t regrets[MOST_ACTIONS], least = INT32_MAX;
        read_codes(visit, codes);
        const int32_t value = visit->values[visit->best];
        for (int a = 0; a < node->count; a++) {
            regrets[a] = (int32_t)to_amount(job, street, codes[a]) - (visit->values[a] - value);
            if (regrets[a] < least) least = regrets[a];
        }
        for (int a = 0; a < node->count; a++) {
            const uint32_t regret = regrets[a] - least;
            if (street == PREFLOP)
                ((uint32_t *)visit->regrets)[a] = regret < LARGEST ? regret : LARGEST;
            else if (street == FLOP) ((uint8_t *)visit->regrets)[a] = to_byte(w, regret);
            else ((uint16_t *)visit->regrets)[a] = to_short(w, regret);
        }
        give(w, visit->parent, visit->action, value);
    }
}

/* Which streets try every action on this deal, in the original's proportions. */
static void set_kind(Deal *deal, int64_t number) {
    const int place = number % CYCLE;
    deal->averages = place == 0;
    deal->try_all = place == 0    ? 1 << PREFLOP | 1 << FLOP | 1 << TURN | 1 << RIVER
                    : place >= 38 ? 1 << PREFLOP | 1 << RIVER
                    : place >= 31 ? 1 << FLOP | 1 << RIVER
                                  : 1 << TURN | 1 << RIVER;
}

/* Train on this many deals, rounded up to whole groups that are worked on side by side. Returns the
   number of deals, or -1 if there is no memory. */
EXPORT int64_t train_run(const Job *job, uint64_t seed, int64_t count) {
    const int64_t side = job->side_by_side;
    Worker w = {.job = job};
    w.deals = malloc(side * sizeof *w.deals);
    w.visits = malloc(side * job->most_visits * sizeof *w.visits);
    int64_t done = w.deals && w.visits ? 0 : -1;
    set_seed(&w, seed);
    for (int64_t number = 1; done >= 0 && done < count; done += side) {
        const int first = number / CYCLE % 2;
        for (int64_t i = 0; i < side; i++) {
            uint8_t cards[9];
            draw_cards(&w, cards);
            look_up(job, cards, &w.deals[i]);
            set_kind(&w.deals[i], number++);
        }
        for (int64_t i = 0; i < side; i++) set_groups(job, &w.deals[i]);
        learn(&w, first);
        learn(&w, 1 - first);
    }
    free(w.deals);
    free(w.visits);
    return done;
}

/* For the tests: the cards that `train_run` deals, nine for each deal, as long as no regret was
   rounded; the groups and the winner of a deal; and how an amount is stored. */

EXPORT void train_cards(uint64_t seed, int64_t count, uint8_t *cards) {
    Worker w = {0};
    set_seed(&w, seed);
    for (int64_t i = 0; i < count; i++) draw_cards(&w, cards + 9 * i);
}

EXPORT int64_t train_look_up(const Job *job, const uint8_t *cards, int32_t *groups) {
    Deal deal;
    look_up(job, cards, &deal);
    set_groups(job, &deal);
    memcpy(groups, deal.group, sizeof deal.group);
    return deal.winner;
}

EXPORT int64_t train_store(const Job *job, uint64_t seed, int64_t street, int64_t amount) {
    Worker w = {.job = job};
    set_seed(&w, seed);
    return street == FLOP ? to_byte(&w, amount) : to_short(&w, amount);
}

EXPORT int64_t train_job_size(void) { return sizeof(Job); }

/* Python needs this to find the file, and calls the functions above directly. */
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, .m_name = "_train", .m_size = -1};

PyMODINIT_FUNC PyInit__train(void) { return PyModule_Create(&module); }
