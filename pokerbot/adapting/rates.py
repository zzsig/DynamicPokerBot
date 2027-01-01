"""Beliefs made of rates: how often a player folds, calls and raises in each situation.

`Prior` holds the rates of the bot's own strategy, where the learning about every opponent starts.
"""

import json
import math
from pathlib import Path

import numpy as np

from pokerbot.adapting.beliefs import Beliefs, shown_chance, softmax
from pokerbot.game.boards import board_table
from pokerbot.game.cards import COMBOS
from pokerbot.game.public import FOLD_, PASSIVE_, RAISE_, HandRecord

GROUPS = ("free", "facing a bet")
# The candidates for `bluff` and for `loose`, the shares of raises and of other decisions that are
# made without regard to the cards.
LOOSENESS = (0.1, 0.35, 0.65, 0.95)
SMALLEST_RATE = 0.005


def legal_mask(situation: str) -> np.ndarray:
    """1 for each of folding, passive play and raising that makes sense there, and 0 for the
    others."""
    return np.array([" free" not in situation, True, "all-in" not in situation], dtype=float)


def group(situation: str) -> str:
    """Situations in one group share evidence: a habit in one hints at the same in others."""
    return "free" if " free" in situation else "facing a bet"


def normalize(rates: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Rates that add up to 1, with none for what `mask` rules out and a little for everything
    else."""
    rates = np.maximum(rates, SMALLEST_RATE) * mask
    return rates / rates.sum()


def habit_chances(weights, order, rates, bluff: float, loose: float) -> np.ndarray:
    """The chance of folding, passive play and raising for each hand, one row per hand.

    A share `bluff` of raises is spread over all hands, and the rest go to the strongest. Of
    the hands left, a share `loose` folds and calls at random and the rest fold weakest first.
    Averaged over `weights`, the result matches `rates` exactly.
    """
    fold_rate, _, raise_rate = rates
    # From here to the end of the function, hands go from weak to strong.
    chance = weights[order]
    chance = chance / chance.sum()
    # The strongest hands that make up `raise_rate` of all: 1 for each hand inside, a part for the
    # one on the edge.
    strongest = (np.clip(np.cumsum(chance) - (1 - raise_rate), 0, chance)
                 / np.where(chance > 0, chance, 1.0))
    raising = (1 - bluff) * strongest + bluff * raise_rate
    # In the same way, the weakest of the hands that are left, which make up `fold_share` of those.
    left = chance * (1 - raising)
    fold_share = fold_rate / (1 - raise_rate)
    weaker = np.cumsum(left) - left
    weakest = np.clip(fold_share * left.sum() - weaker, 0, left) / np.where(left > 0, left, 1.0)
    folding = (1 - raising) * ((1 - loose) * weakest + loose * fold_share)
    table = np.empty((len(COMBOS), 3))
    table[order, FOLD_] = folding
    table[order, RAISE_] = raising
    table[:, PASSIVE_] = 1 - table[:, FOLD_] - table[:, RAISE_]
    return table


class RateBeliefs(Beliefs):
    """Beliefs made of rates by situation, and how loosely hands are chosen."""

    bluff: float
    loose: float

    def rates(self, situation: str) -> np.ndarray:
        raise NotImplementedError

    def chances(self, state, seat, weights):
        return habit_chances(weights, board_table(state.board).order,
                             self.rates(state.situation(seat)), self.bluff, self.loose)


class Prior(RateBeliefs):
    """The baseline strategy's own habits: where every opponent model starts."""

    def __init__(self, rates: dict, style: np.ndarray, fingerprint: str = ""):
        """`style` is a log-weight for each (bluff, loose) pair in LOOSENESS x LOOSENESS."""
        self.table = {name: np.asarray(row, dtype=float) for name, row in rates.items()}
        self.style = np.asarray(style, dtype=float)
        self.fingerprint = fingerprint
        self.bluff, self.loose = style_means(self.style)
        self._averages = {}
        for name in GROUPS:
            rows = [row for key, row in self.table.items() if group(key) == name]
            self._averages[name] = np.mean(rows, axis=0) if rows else np.ones(3) / 3

    def rates(self, situation):
        row = self.table.get(situation)
        if row is None:  # the baseline never met it
            row = self._averages[group(situation)]
        return normalize(row, legal_mask(situation))

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({
            "fingerprint": self.fingerprint, "style": self.style.tolist(),
            "rates": {name: row.tolist() for name, row in sorted(self.table.items())},
        }, indent=1) + "\n")

    @classmethod
    def load(cls, path: Path) -> "Prior":
        saved = json.loads(path.read_text())
        return cls(saved["rates"], saved["style"], saved["fingerprint"])


def style_means(log_weights: np.ndarray) -> tuple[float, float]:
    """The average `bluff` and `loose` for log weights of each pair of them."""
    weights, values = softmax(log_weights), np.array(LOOSENESS)
    return float(weights.sum(axis=1) @ values), float(weights.sum(axis=0) @ values)


class OtherStyle(RateBeliefs):
    """The same rates with another way of choosing hands."""

    def __init__(self, beliefs: RateBeliefs, bluff: float, loose: float):
        self.rates, self.bluff, self.loose = beliefs.rates, bluff, loose


def style_likelihood(beliefs: RateBeliefs, record: HandRecord) -> np.ndarray:
    """The log chance of the shown cards for each (bluff, loose) pair."""
    def chance(bluff: float, loose: float) -> float:
        reader = OtherStyle(beliefs, bluff, loose).read_record(record)
        return math.log(shown_chance(reader.weights, record.shown))

    return np.array([[chance(bluff, loose) for loose in LOOSENESS] for bluff in LOOSENESS])
