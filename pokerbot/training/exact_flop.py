"""What each hand wins from a flop on, with all cards that can come or with random ones."""

import ctypes
import math
import threading
from dataclasses import dataclass, replace
from random import Random

import numpy as np

from pokerbot.game.suits import board_numbers, different_flops, rename
from pokerbot.shared.native import point_to
from pokerbot.strategies.strategy import RAISE_STRENGTH
from pokerbot.strategies.trained import RIVER_GROUPS, TrainedStrategy
from pokerbot.training.c_exact import NO_GROUP, TOO_SMALL, Job, c_functions

HANDS = 1326
# The two cards of each hand, in the order of `hand_number`.
HIGH, LOW = np.array([(high, low) for high in range(52) for low in range(high)]).T
TURNS_LEFT, RIVERS_LEFT = 45, 44  # for two players with known hands

_kept = threading.local()


def _working_space(size: int) -> int:
    """Memory for the C part. Each thread keeps its own, because asking for new memory for every
    flop took as long as the work."""
    if getattr(_kept, "space", None) is None or _kept.space.nbytes < size:
        _kept.space = np.empty(size, dtype=np.uint8)
    return _kept.space.ctypes.data


@dataclass(frozen=True)
class Next:
    """A card that can come, and how many cards it stands for."""

    card: int
    weight: float
    same: tuple  # the suit changes that still leave the board as it is


def next_cards(board, same) -> list[Next]:
    """The cards that can follow, leaving out those that only differ by a suit change."""
    found = []
    for card in range(52):
        if card not in board and card == min(rename(card, suits) for suits in same):
            left = tuple(suits for suits in same if rename(card, suits) == card)
            found.append(Next(card, len(same) / len(left), left))
    return found


def hand_numbers(board) -> tuple[np.ndarray, np.ndarray]:
    """Which hands avoid the board, and their positions among those, as in `hand_number`."""
    cards = np.array(board)[:, None]
    possible = ((cards != HIGH) & (cards != LOW)).all(axis=0)
    high = HIGH[possible] - (cards < HIGH[possible]).sum(axis=0)
    low = LOW[possible] - (cards < LOW[possible]).sum(axis=0)
    return possible, high * (high - 1) // 2 + low


class Board:
    """A flop and the cards that can follow it: all of them, or one random turn and river."""

    def __init__(self, strategy: TrainedStrategy, flop: int, rng: Random | None = None):
        cards, same = different_flops()[flop]
        turns = self._pick(next_cards(cards, same), rng)
        rivers = [self._pick(next_cards((*cards, turn.card), turn.same), rng) for turn in turns]
        groups = np.zeros((len(turns), HANDS), dtype=np.int64)
        for row, turn in zip(groups, turns):
            possible, numbers = hand_numbers((*cards, turn.card))
            board = board_numbers("turn")[*cards, turn.card]
            row[possible] = strategy._groups[2][board * math.comb(48, 2) + numbers]
        every_river = [river for after in rivers for river in after]

        self.arrays = {
            "flop": np.array(cards), "flop_suits": np.array(same), "turn_groups": groups,
            "turns": np.array([turn.card for turn in turns]),
            # A hand that ends early counts once, so later ones must be averages over the cards.
            "turn_weights": np.array([turn.weight for turn in turns]) / TURNS_LEFT,
            "turn_suits": np.array([suits for turn in turns for suits in turn.same]),
            "turn_suit_starts": np.cumsum([0] + [len(turn.same) for turn in turns]),
            "rivers": np.array([river.card for river in every_river]),
            "river_starts": np.cumsum([0] + [len(after) for after in rivers]),
            "river_weights": np.array([river.weight for river in every_river]) / RIVERS_LEFT,
            "river_groups": strategy._river_groups.astype(np.int64),
        }
        self.counts = {"flop_suit_count": len(same), "turn_count": len(turns)}

    @staticmethod
    def _pick(cards: list[Next], rng: Random | None) -> list[Next]:
        """All of these cards, or a random one that stands for all."""
        if rng is None:
            return cards
        weights = [card.weight for card in cards]
        return [replace(rng.choices(cards, weights)[0], weight=sum(weights))]


def value_flop(tree, board: Board, me: int, best_from: int, tables, reach) -> np.ndarray:
    """What each hand of player `me` wins at each of the `starts` of the `Tree`, in small blinds.

    `tables` has {street: shares} for each player, and `reach` the chance that the other player
    gets there with each hand. The values are added up over all hands of the other player, and
    are averages over the cards to come.
    """
    arrays = {"rows": tree.rows, "starts": tree.starts, **board.arrays}
    job = Job(me=me, best_from=best_from, raise_from=RAISE_STRENGTH,
               row_count=len(tree.rows), start_count=len(tree.starts), **board.counts,
               **point_to(arrays))
    for player in range(2):
        for street, table in tables[player].items():
            job.shares[player][street] = table.ctypes.data
            job.groups[street] = table.shape[1]
    values = np.empty((len(tree.starts), HANDS), dtype=np.float32)
    space = _working_space(c_functions().exact_space(tree.spots))
    result = c_functions().exact_flop(ctypes.byref(job), reach, values, tree.spots, space)
    if result == TOO_SMALL:
        raise RuntimeError("The betting tree needs more memory than was worked out for it")
    if result == NO_GROUP:
        raise ValueError(f"{RIVER_GROUPS} has no group for a hand on {board.arrays['flop']}")
    return values
