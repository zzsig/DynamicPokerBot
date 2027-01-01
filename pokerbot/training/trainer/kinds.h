/* Hands that the turn and river can treat alike. types.h explains kinds and items. */

#ifndef POKERBOT_TRAINER_KINDS_H
#define POKERBOT_TRAINER_KINDS_H

#include "types.h"

/* Finds the kinds: equal hands are of one kind if their groups are the same as well. Returns how
   many there are. */
static int list_kinds(const Board *b, Kinds *z) {
    int n = 0;
    for (int e = 0, start = 0; e < b->end_count; start = b->ends[e++]) {
        const int first = n; /* of this run of equal hands */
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
        for (int k = first; k < n; k++) z->before[k] = first, z->upto[k] = n;
    }
    return n;
}

/* Lists the kinds that occur together with each card, from number `n` on, and puts the kind of each
   in `kind`. Returns where the list ends. */
static int list_cards(const Board *b, Kinds *z, int n, int32_t *kind) {
    int32_t with[52][51], count[52] = {0}; /* the hands with each card */
    for (int h = 0; h < HANDS; h++) {
        with[b->high[h]][count[b->high[h]]++] = h;
        with[b->low[h]][count[b->low[h]]++] = h;
    }
    for (int c = 0; c < 52; c++) {
        if (!count[c]) continue;
        const int first = z->part[z->parts++] = n;
        for (int i = 0; i < count[c];) {
            const int run = z->before[z->kind_of[with[c][i]]], start = n;
            for (; i < count[c] && z->before[z->kind_of[with[c][i]]] == run; i++) {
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
    return n;
}

/* Fills in all of `kinds` for the board. */
static void find_kinds(Work *w) {
    Kinds *z = &w->kinds;
    int32_t kind[MOST_ITEMS]; /* of each item after the first part */
    const int kinds = z->kinds = list_kinds(&w->board, z);
    z->part[0] = 0;
    z->parts = 1;
    int n = list_cards(&w->board, z, kinds, kind);
    z->part[z->parts] = z->tail = n;
    for (int k = 0; k < kinds; k++) {
        kind[n] = k;
        z->number[n++] = 0;
    }
    z->items = n;
    for (int s = TURN; s <= RIVER; s++)
        for (int i = kinds; i < n; i++) z->place[s][i] = z->place[s][kind[i]];
}

#endif
