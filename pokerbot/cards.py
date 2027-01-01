"""Cards as two-character strings such as "As", with hand evaluation by eval7."""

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
