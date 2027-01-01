"""Hand strengths and showdown results for every possible hand on one board."""

from functools import lru_cache
from itertools import combinations
from random import Random

import eval7
import numpy as np

from pokerbot.game.cards import CARD, COMBOS, DECK, EVAL7, preflop_class

COMBO_INDEX = {frozenset(combo): i for i, combo in enumerate(COMBOS)}
HOLDS = {card: np.array([card in combo for combo in COMBOS]) for card in DECK}
_PAIRS = [(EVAL7[a], EVAL7[b]) for a, b in COMBOS]
# How many ways of dealing the rest of the board are tried, by the number of cards out.
RUNOUTS = {0: 600, 3: 20, 4: 16}


def combo_index(hole) -> int:
    return COMBO_INDEX[frozenset(hole)]


class BoardTable:
    """Everything the opponent model needs to know about one board. Use `board_table`."""

    def __init__(self, board: tuple[str, ...]):
        rest = [card for card in DECK if card not in board]
        missing = 5 - len(board)
        if missing:
            # Seeded by the board, so the same board always gives the same numbers.
            rng = Random(f"runouts-{board}")
            every = list(combinations(rest, missing)) if missing <= 2 else None
            count = RUNOUTS[len(board)]
            runouts = (rng.sample(every, count) if every
                       else [tuple(rng.sample(rest, missing)) for _ in range(count)])
        else:
            runouts = [()]
        self._values = np.array([_values(board + runout) for runout in runouts])
        self.possible = ~np.any([HOLDS[card] for card in board], axis=0) if board else (
            np.ones(len(COMBOS), dtype=bool))
        self.strength = self._strengths()
        self.order = np.argsort(self.strength, kind="stable")
        self._outcomes = {}

    def _strengths(self) -> np.ndarray:
        """The share of possible hands each hand is better than, from 0 to 1. Ties count half.

        Hands are compared by how many others they beat on average over the cards to come, so 1
        is always the best hand and 0 the worst, on every street.
        """
        total, count = np.zeros(len(COMBOS)), np.zeros(len(COMBOS))
        for values in self._values:
            total += _ranks(values, values > 0)
            count += values > 0
        strength = total / np.maximum(count, 1)
        if len(self._values) == RUNOUTS[0]:  # before the flop, suits do not matter
            names = np.array([preflop_class(combo) for combo in COMBOS])
            for name in np.unique(names):
                strength[names == name] = strength[names == name].mean()
        return _ranks(strength, self.possible)

    def outcomes(self, hole) -> np.ndarray:
        """`hole`'s average showdown result (1 win, 0 tie, -1 loss) against each hand."""
        mine = combo_index(hole)
        if mine not in self._outcomes:
            values = self._values[self._values[:, mine] > 0]
            valid = values > 0
            won = np.sign(values[:, [mine]] - values) * valid
            self._outcomes[mine] = won.sum(axis=0) / np.maximum(valid.sum(axis=0), 1)
        return self._outcomes[mine]


def _ranks(values: np.ndarray, included: np.ndarray) -> np.ndarray:
    """The share of the included values that each of them is above, or 0 if not included."""
    ranked = np.sort(values[included])
    middle = (np.searchsorted(ranked, values[included], "left")
              + np.searchsorted(ranked, values[included], "right")) / 2
    result = np.zeros(len(values))
    result[included] = middle / len(ranked)
    return result


def against(high: np.ndarray, low: np.ndarray, reach: np.ndarray) -> np.ndarray:
    """The total `reach` of the hands that share no card with each hand. `high` and `low` have the
    numbers of each hand's cards."""
    by_card = np.bincount(high, reach, 52) + np.bincount(low, reach, 52)
    return reach.sum() - by_card[high] - by_card[low] + reach


@lru_cache(maxsize=256)
def margins(board: tuple[str, ...]) -> dict[tuple[int, int], int]:
    """For each hand (higher card number first), hands it beats minus hands that beat it.

    Before the river, this compares the hands as they are now.
    """
    shared = [EVAL7[card] for card in board]
    cards = [CARD[card] for card in DECK if card not in board]
    count = len(cards)
    values = np.zeros((count, count), dtype=np.int64)  # by the places of both cards in `cards`
    for i, j in combinations(range(count), 2):
        values[i, j] = values[j, i] = eval7.evaluate(
            [EVAL7[DECK[cards[i]]], EVAL7[DECK[cards[j]]], *shared])
    low, high = np.triu_indices(count, 1)
    mine = values[low, high]
    ranked = np.sort(mine)
    weaker, not_stronger = (np.searchsorted(ranked, mine, side) for side in ("left", "right"))
    margin = weaker - (len(mine) - not_stronger)
    # An opponent cannot hold either of our cards, so take those hands out again. For a hand with
    # cards i and j, `wins[i, j, k]` compares it with the one that has k in the place of j.
    wins = np.sign(values[:, :, None] - values[:, None, :])
    places = np.arange(count)
    wins[:, places, places] = 0  # the same hand
    wins[places, :, places] = 0  # k is i, which is no hand
    with_first = wins.sum(axis=2)
    margin = margin - with_first[low, high] - with_first[high, low]
    return {(cards[j], cards[i]): int(value) for i, j, value in zip(low, high, margin)}


def hand_values(board, indexes) -> np.ndarray:
    """The values on a full board of the hands with these places in COMBOS."""
    shared = [EVAL7[card] for card in board]
    return np.array([eval7.evaluate([*_PAIRS[i], *shared]) for i in indexes], dtype=np.int64)


def _values(board) -> np.ndarray:
    """Each hand's value on a full board, or 0 if it shares a card with the board."""
    values = hand_values(board, range(len(COMBOS)))
    for card in board:
        values[HOLDS[card]] = 0
    return values


@lru_cache(maxsize=512)
def _table(board):
    return BoardTable(board)


def warm_up() -> None:
    """Fill the before-the-flop table, so that forked processes share it."""
    table = board_table(())
    for combo in COMBOS:
        table.outcomes(combo)


def board_table(board) -> BoardTable:
    # The order of the cards does not matter, so share one table between all orders.
    return _table(tuple(sorted(board)))
