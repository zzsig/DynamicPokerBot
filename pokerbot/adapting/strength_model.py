"""The model that looks for the hand strengths at which an opponent folds and raises. See
`StrengthModel`."""

import numpy as np

from pokerbot.adapting.beliefs import Beliefs, LearningSettings, softmax, step_chances
from pokerbot.adapting.rates import GROUPS, group
from pokerbot.game.boards import board_table
from pokerbot.game.public import FOLD_, RAISE_, HandRecord, PublicState, price

BINS = 20  # hand strengths, from 0 to 1, are rounded to this many steps


def _above(strengths, cut) -> np.ndarray:
    """Close to 0 for strengths below `cut` and close to 1 for those above it."""
    return 1 / (1 + np.exp(np.clip((cut - strengths) / 0.02, -50, 50)))


class StrengthModel(Beliefs):
    """A belief over simple rules: raise above one strength, fold below another.

    The fold limit may rise with the price of calling. Part of the time the player raises, or
    folds and calls, without regard to the cards. Every combination of the values below is a
    candidate, weighted by how well it explains what was seen. Strength is the share of possible
    hands this one is better than, as in `BoardTable`.

    The tables below have a row for each rule and a column for each step of strength.
    """

    RAISE_ABOVE = (0.5, 0.6, 0.7, 0.8, 0.87, 0.93, 0.97, 1.2)
    RANDOM_RAISES = (0.01, 0.1, 0.25, 0.45)
    FOLD_BELOW = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    PRICE_EFFECT = (0.0, 0.3, 0.6)
    RANDOM_FOLDS = (0.02, 0.2, 0.5)  # and as many random calls

    def __init__(self, settings: LearningSettings = LearningSettings()):
        self.settings = settings
        self._middle = (np.arange(BINS) + 0.5) / BINS  # the strength in the middle of each step
        # The chance that each raise rule raises.
        self._raising = np.array([random + (1 - random) * _above(self._middle, cut)
                                  for cut in self.RAISE_ABOVE for random in self.RANDOM_RAISES])
        self._fold_rules = [(cut, slope, random) for cut in self.FOLD_BELOW
                            for slope in self.PRICE_EFFECT for random in self.RANDOM_FOLDS]
        self._folding = {}
        # Log weights: of the raise rules without a bet to call, and with one of each raise rule
        # (row) together with each fold rule (column).
        self._free = np.zeros(len(self._raising))
        self._facing = np.zeros((len(self._raising), len(self._fold_rules)))
        self.seen = dict.fromkeys(GROUPS, 0.0)
        self._cache = {}

    def evidence(self, situation: str) -> float:
        return self.settings.strength_share * self.seen[group(situation)]

    def _fold_table(self, cost: float) -> np.ndarray:
        """The chance that each fold rule folds, if the player does not raise."""
        if cost not in self._folding:
            self._folding[cost] = np.array([
                random / 2 + (1 - random) * (1 - _above(self._middle, cut + slope * cost))
                for cut, slope, random in self._fold_rules])
        return self._folding[cost]

    def _by_step(self, situation: str, cost: float) -> np.ndarray:
        """The three chances for each step of strength, averaged over the rules."""
        free, can_raise = " free" in situation, "all-in" not in situation
        key = free, can_raise, cost
        if key not in self._cache:
            rules = softmax(self._free if free else self._facing)
            raise_rules = rules if free else rules.sum(axis=1)
            raises = raise_rules @ self._raising if can_raise else np.zeros(BINS)
            if free:
                folds = np.zeros(BINS)
            elif can_raise:  # r: raise rule, f: fold rule, s: step of strength
                folds = np.einsum("rf,rs,fs->s", rules, 1 - self._raising, self._fold_table(cost),
                                  optimize=True)
            else:
                folds = rules.sum(axis=0) @ self._fold_table(cost)
            self._cache[key] = np.stack([folds, 1 - folds - raises, raises], axis=1)
        return self._cache[key]

    def chances(self, state, seat, weights):
        return self.by_strength(state, seat, board_table(state.board).strength)

    def by_strength(self, state, seat, strength: np.ndarray) -> np.ndarray:
        """The three chances, along a new last axis, for hands of any strengths."""
        return self._by_step(state.situation(seat), _rounded_price(state, seat))[_bins(strength)]

    def learn(self, record: HandRecord, decisions) -> None:
        for state, weights, action, _ in decisions:
            situation = state.situation(1 - record.seat)
            bins = _bins(board_table(state.board).strength)
            self._learn_action(situation, _rounded_price(state, 1 - record.seat), action,
                               step_chances(bins, weights, record.shown, BINS))
            self.seen[group(situation)] += 1
        self._cache = {}

    def _learn_action(self, situation, cost, action, strengths) -> None:
        """Weigh each rule by how likely it made `action`. `strengths` has the chance of each step
        of strength."""
        can_raise = "all-in" not in situation
        raising = self._raising if can_raise else np.zeros_like(self._raising)
        if " free" in situation:
            raises = raising @ strengths
            self._free += np.log(raises if action == RAISE_ else 1 - raises)
        elif action == RAISE_:
            self._facing += np.log(raising @ strengths)[:, None]
        else:
            folding = self._fold_table(cost)
            chosen = folding if action == FOLD_ else 1 - folding
            self._facing += np.log(((1 - raising) * strengths) @ chosen.T)

    def fade(self, keep: float) -> None:
        self._free *= keep
        self._facing *= keep
        self._free -= self._free.max()
        self._facing -= self._facing.max()
        for name in self.seen:
            self.seen[name] *= keep
        self._cache = {}


def _bins(strength: np.ndarray) -> np.ndarray:
    return np.minimum((strength * BINS).astype(int), BINS - 1)


def _rounded_price(state: PublicState, seat: int) -> float:
    return round(20 * price(state, seat)) / 20
