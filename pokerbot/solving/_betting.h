/* The walk through the betting on one street, which _solver.c and _flop.c share.

   `reach` is how likely the other player is to hold each hand and to have played this way with it.
   `values` is what the walking player wins with each hand, weighted by the chance that the other
   player gets here. Both have a row for each situation and `n` columns. */

#ifndef POKERBOT_BETTING_H
#define POKERBOT_BETTING_H

#include <math.h>

#include "../shared/_common.h"

enum { LEARN, BEST, AVERAGE };

/* One betting situation. Its kind is ACTS if somebody has to act. Then `child` is the situation
   after the first move, and the others follow it. */
typedef struct { int64_t kind, player, child, count, slot, amount; } Row;
enum { ACTS, FOLDED, SHOWDOWN, CARD_COMES };

/* The betting on one street, walked for player `me`. */
typedef struct {
    const Row *rows;
    int64_t count;
    int me, mode;
    float *reach, *values, *regrets, *sums, *shares;
    int64_t *where; /* which row of `reach` belongs to each situation */
    const int64_t *locks; /* for each situation, its first row in `locked`, or -1 */
    const float *locked;
    /* The habits of a player, blended into what they learn: how much of their play follows the
       habits in each situation, and the habits themselves, laid out like the sums. */
    const float *habit_shares, *habits;
} Street;

/* Turn each column's positive weights into probabilities, or equal ones if there are none. */
INLINE void to_shares(const float *restrict weights, int64_t moves, int64_t n,
                      float *restrict out) {
    float *restrict total = out + moves * n; /* one spare row */
    memset(total, 0, n * sizeof(float));
    for (int64_t a = 0; a < moves; a++)
        for (int64_t h = 0; h < n; h++) {
            const float w = weights[a * n + h];
            total[h] += w > 0 ? w : 0;
        }
#ifdef QUICK_SHARES /* faster, and rounds a little differently */
#define SHARE(w, total) ((w) * (total))
    for (int64_t h = 0; h < n; h++) total[h] = total[h] > 0 ? 1 / total[h] : 0;
#else
#define SHARE(w, total) ((w) / ((total) > 0 ? (total) : 1))
#endif
    const float equal = 1.0f / moves;
    for (int64_t a = 0; a < moves; a++)
        for (int64_t h = 0; h < n; h++) {
            const float w = weights[a * n + h];
            const float share = SHARE(w > 0 ? w : 0, total[h]);
            out[a * n + h] = total[h] > 0 ? share : equal;
        }
}

/* How much of the play at row `i` follows habits. The sums already include them. */
INLINE float habit_share(const Street *s, int64_t i) {
    return s->mode == LEARN && s->habits ? s->habit_shares[i] : 0;
}

/* The strategy at row `i`, without any habits. */
INLINE const float *shares_at(const Street *s, int64_t i, int64_t n) {
    if (s->locks && s->locks[i] >= 0) return s->locked + s->locks[i] * n;
    to_shares((s->mode == LEARN ? s->regrets : s->sums) + s->rows[i].slot * n, s->rows[i].count, n,
              s->shares);
    return s->shares;
}

/* How likely the other player is to get to each situation. `reach` starts with one row. */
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
                after[h] = before[h]
                           * ((1 - habit) * shares[a * n + h] + habit * habits[a * n + h]);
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

/* What the walking player gets where somebody folded. */
INLINE float fold_amount(const Row *row, int me) {
    return (float)(row->player == me ? -row->amount : row->amount);
}

/* Let early rounds, which were played badly, count for less. `sums` may be missing. */
static void discount(float *restrict regrets, float *restrict sums, int64_t size, int64_t visit) {
    if (!visit) return;
    const double power = pow((double)visit, 1.5);
    const float gain = (float)(power / (power + 1));
    const float share = (float)pow((double)visit / (visit + 1), 2);
    for (int64_t i = 0; i < size; i++) regrets[i] *= regrets[i] > 0 ? gain : 0.5f;
    if (sums)
        for (int64_t i = 0; i < size; i++) sums[i] *= share;
}

#endif
