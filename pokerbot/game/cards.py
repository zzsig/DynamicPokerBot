"""Cards as two-character strings such as "As", with hand evaluation by eval7."""

from functools import lru_cache
from itertools import combinations

import eval7

RANKS = "23456789TJQKA"
SUITS = "cdhs"
DECK = tuple(rank + suit for rank in RANKS for suit in SUITS)
CARD = {name: number for number, name in enumerate(DECK)}
COMBOS = tuple(combinations(DECK, 2))  # all 1,326 two-card hands
EVAL7 = {name: eval7.Card(name) for name in DECK}


def hand_value(cards) -> int:
    """Strength of the best five-card hand in five to seven cards. Higher wins."""
    return eval7.evaluate([EVAL7[card] for card in cards])


def compare(hole_a, hole_b, board) -> int:
    """1 if A wins the showdown, -1 if B wins, 0 for a tie."""
    a, b = hand_value(hole_a + board), hand_value(hole_b + board)
    return (a > b) - (a < b)


def preflop_class(hole) -> str:
    """One of the 169 starting hands, such as "AKs", "T9o" or "77"."""
    a, b = sorted(hole, key=lambda card: RANKS.index(card[0]), reverse=True)
    if a[0] == b[0]:
        return a[0] + b[0]
    return a[0] + b[0] + ("s" if a[1] == b[1] else "o")


@lru_cache(maxsize=1 << 16)
def strength(hole: tuple[str, ...], board: tuple[str, ...]) -> float:
    """Roughly the share of random hands this one is ahead of right now, from 0 to 1."""
    if not board:
        high, low = sorted((RANKS.index(card[0]) for card in hole), reverse=True)
        if high == low:
            return 0.6 + high / 30
        suited = hole[0][1] == hole[1][1]
        return min(0.95, (high + low) / 28 + 0.06 * suited + 0.04 * (high - low <= 2))
    mine = hand_value(hole + board)
    rest = [card for card in DECK if card not in hole + board]
    wins = total = 0.0
    for pair in combinations(rest, 2):
        theirs = hand_value(pair + board)
        wins += 1.0 if mine > theirs else 0.5 if mine == theirs else 0.0
        total += 1
    return wins / total
