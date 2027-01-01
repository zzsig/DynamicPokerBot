"""The play before the flop, worked out for every pair of hands at once."""

from functools import lru_cache

import numpy as np

from pokerbot.game.boards import against
from pokerbot.game.cards import DECK, strength
from pokerbot.game.suits import SUIT_ORDERS, hand_number, rename
from pokerbot.strategies.strategy import RAISE_STRENGTH
from pokerbot.training.c_exact import FOLDED
from pokerbot.training.exact_flop import HANDS, HIGH, LOW
from pokerbot.training.tree import Tree


@lru_cache(maxsize=1)
def _strengths() -> np.ndarray:
    return np.array([strength((DECK[high], DECK[low]), ()) for high, low in zip(HIGH, LOW)])


@lru_cache(maxsize=1)
def _suit_changes() -> np.ndarray:
    """For each suit change, the number that each hand gets."""
    return np.array([[hand_number((rename(high, suits), rename(low, suits)))
                      for high, low in zip(HIGH, LOW)] for suits in SUIT_ORDERS])


def average_all_suits(values: np.ndarray) -> np.ndarray:
    """`values` has a number for each hand in its last axis. Average it over all suit changes."""
    return values[..., _suit_changes()].mean(axis=-2)


def _chance(tree: Tree, row, action: int, shares) -> np.ndarray:
    """How often each hand takes this action before the flop."""
    if row["count"] == 1:
        return np.ones(HANDS)
    chance = shares.preflop[row["player"]][row["slot"] + action].astype(np.float64)
    calls = np.where(_strengths() >= row["call_from"], 0, 1)
    rule = np.where((row["raise"] >= 0) & (_strengths() >= RAISE_STRENGTH), row["raise"], calls)
    return np.where(chance < 0, rule == action, chance)


def _fold_amount(row, me: int) -> int:
    return -row["amount"] if row["player"] == me else row["amount"]


def before_flop(tree: Tree, me: int, mine, theirs) -> tuple[np.ndarray, np.ndarray, float]:
    """How likely each of my hands and of theirs is to get to each of the tree's `starts`, and
    what folds before the flop win me, added up over all pairs of hands."""
    own, reach = (np.zeros((len(tree.starts), HANDS), dtype=np.float32) for _ in range(2))
    place = {row: i for i, row in enumerate(tree.starts)}
    folds = 0.0
    waiting = [(0, np.ones(HANDS), np.ones(HANDS))]
    while waiting:
        number, my_chance, their_chance = waiting.pop()
        row = tree.rows[number]
        if row["kind"] == FOLDED:
            folds += _fold_amount(row, me) * float(my_chance @ against(HIGH, LOW, their_chance))
        elif number in place:
            own[place[number]], reach[place[number]] = my_chance, their_chance
        else:
            for action in range(row["count"]):
                child = int(row["child"]) + action
                if row["player"] == me:
                    chance = _chance(tree, row, action, mine)
                    waiting.append((child, my_chance * chance, their_chance))
                else:
                    chance = _chance(tree, row, action, theirs)
                    waiting.append((child, my_chance, their_chance * chance))
    return own, reach, folds


def best_before_flop(tree: Tree, me: int, theirs, later: np.ndarray) -> float:
    """What the best play before the flop wins, added up over all pairs of hands, if `later` has
    what each hand wins from each of the tree's `starts`."""
    place = {row: i for i, row in enumerate(tree.starts)}

    def value(number: int, reach: np.ndarray) -> np.ndarray:
        row = tree.rows[number]
        if row["kind"] == FOLDED:
            return _fold_amount(row, me) * against(HIGH, LOW, reach)
        if number in place:
            return later[place[number]]
        mine = row["player"] == me
        values = [value(int(row["child"]) + action,
                        reach if mine else reach * _chance(tree, row, action, theirs))
                  for action in range(row["count"])]
        return np.max(values, axis=0) if mine else np.sum(values, axis=0)

    return float(value(0, np.ones(HANDS)).sum())
