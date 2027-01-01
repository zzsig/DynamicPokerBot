"""The model that starts from strong play and looks for a leak. See `LeakModel`."""

import itertools

import numpy as np

from pokerbot.adapting.beliefs import Beliefs, softmax, step_chances
from pokerbot.adapting.player_types import (
    BLIND, SPOTS, STEPS, hand_steps, kind_of, player_types, spot_of,
)
from pokerbot.adapting.rates import Prior
from pokerbot.game.public import FOLD_, PASSIVE_, RAISE_, HandRecord, PublicState


def leaking(folds: float, raises: float) -> np.ndarray:
    """What a leak makes of a strong player's actions: a row for each action after it, a column for
    each before.

    With `folds` or `raises` below 1 the player keeps that share of those actions and plays
    passively instead of the rest. Above 1 it is the other way round: at 4 they keep a quarter of
    their passive play and fold or raise instead of the rest. The share is the same with every hand.
    """
    result = np.eye(3)
    for action, factor in ((FOLD_, folds), (RAISE_, raises)):
        source, target = (action, PASSIVE_) if factor < 1 else (PASSIVE_, action)
        change = np.eye(3)
        change[source, source] = min(factor, 1 / factor)
        change[target, source] = 1 - change[source, source]
        result = change @ result
    return result


class LeakModel(Beliefs):
    """A strong player who folds or raises more or less often than they should with the same hands.

    How often someone acts in some way does not show a leak by itself, because it also depends on
    their hands. Someone who raises too seldom still holds strong hands after a check or a call, so
    later they fold less than usual without calling too much. So each leak is weighed by how likely
    it makes every action with the hands that the player could hold then.

    The button's first action before the flop is taken as a matter of style. Strong players differ
    there the most, and nobody can answer a mistake before it is made. So how often they fold or
    raise then only says which hands they go on with, and nothing about leaks elsewhere.

    In the sums written with `einsum`, k stands for a strong strategy, g for a leak, b and a for an
    action before and after the leak, and x for a step of strength.
    """

    # For folds and for raises, as in `leaking`. The one in the middle is no leak.
    FACTORS = tuple(10 ** (step / 5) for step in range(-3, 4))
    SPREAD = 0.9  # how large leaks are, as the standard deviation of the logarithm of the factors
    ONE_KIND = 3.0  # how much likelier a leak is that is only about folding or only about raising
    LEAKY = 0.5  # the starting chance of a leak that shows in most spots
    # The chance that a spot has that same leak, and that it has none. Otherwise it has any or none.
    SAME, SOUND = 0.6, 0.2

    def __init__(self, prior: Prior):
        self.types = player_types(prior)
        leaks = np.array(list(itertools.product(self.FACTORS, repeat=2)))
        # Nobody folds when checking is free, or raises when they can't.
        self._changes = {
            (can_fold, can_raise): np.array([
                leaking(folds if can_fold else 1.0, raises if can_raise else 1.0)
                for folds, raises in leaks])
            for can_fold, can_raise in itertools.product((False, True), repeat=2)}
        # The chance of each leak for a player without any (`none`), and for one who has some
        # (`likely`).
        none = (leaks == 1).all(axis=1).astype(float)
        likely = np.exp(-(np.log(leaks) ** 2).sum(axis=1) / (2 * self.SPREAD ** 2))
        likely *= np.where((leaks == 1).any(axis=1), self.ONE_KIND, 1.0) * (1 - none)
        likely /= likely.sum()
        # The starting chance of each leak to be the one that shows in most spots.
        self._start = (1 - self.LEAKY) * none + self.LEAKY * likely
        # The chance of each leak in a single spot (column), given the one that shows in most spots
        # (row).
        self._in_a_spot = (self.SAME * np.eye(len(leaks)) + self.SOUND * none
                           + (1 - self.SAME - self.SOUND) * (none + likely) / 2)
        # Log weights of the leaks in each spot, one row for each strong strategy.
        self._logs = {spot: np.zeros((self.types.strategies, len(leaks))) for spot in SPOTS}
        self._cache = {}

    def leak(self, state: PublicState, seat: int) -> np.ndarray:
        """What the opponent's leaks probably make of a strong player's actions, in the form of
        `leaking`."""
        spot, change, _ = self._here(state, seat)
        return np.einsum("kg,gab->ab", self._shares()[spot], change)

    def by_step(self, state: PublicState, seat: int, leaks: bool = True) -> np.ndarray:
        """The three chances for each step of strength, with their leaks or as if they had none.

        Without leaks they play like the known strong strategies, each weighed by how well it
        explains them, and only their first action of a hand keeps its own style.
        """
        key = (*kind_of(state, seat), state.can_raise(seat), leaks)
        if key not in self._cache:
            spot, change, strong = self._here(state, seat)
            shares = self._shares()[spot]
            self._cache[key] = (np.einsum("kg,gab,bkx->xa", shares, change, strong, optimize=True)
                                if leaks or spot == BLIND else
                                np.einsum("k,akx->xa", shares.sum(axis=1), strong))
        return self._cache[key]

    def chances(self, state, seat, weights):
        return self.by_step(state, seat)[hand_steps(state.board)]

    def learn(self, record: HandRecord, decisions) -> None:
        for state, weights, action, _ in decisions:
            spot, change, strong = self._here(state, 1 - record.seat)
            strengths = step_chances(hand_steps(state.board), weights, record.shown, STEPS)
            chances = np.einsum("gb,bkx,x->kg", change[:, action], strong, strengths, optimize=True)
            self._logs[spot] += np.log(chances)
        self._cache = {}

    def fade(self, keep: float) -> None:
        for logs in self._logs.values():
            logs *= keep
        self._cache = {}

    def _here(self, state, seat):
        """The spot, what each leak changes there, and what each strong strategy does by step of
        strength."""
        kind, size = kind_of(state, seat)
        can_raise = state.can_raise(seat)
        return (spot_of(kind), self._changes[state.to_call(seat) > 0, can_raise],
                self.types.strong_rules(kind, size, can_raise))

    def _shares(self) -> dict[str, np.ndarray]:
        """The chance of each strong strategy (row) and leak (column) in each spot."""
        if "shares" not in self._cache:
            # How well each strategy with each leak explains what was seen in a spot.
            fits = {spot: np.exp(logs - logs.max()) for spot, logs in self._logs.items()}
            # How well each leak explains a spot if it is the one that shows in most spots. The
            # first action of a hand has nothing to do with that.
            explained = {spot: self._in_a_spot @ fit.sum(axis=0) for spot, fit in fits.items()
                         if spot != BLIND}
            common = softmax(np.log(self._start) + sum(np.log(row) for row in explained.values()))
            shares = {BLIND: fits[BLIND] * self._start}
            for spot, own in explained.items():
                # Dividing by `own` leaves what all other spots say about the leak that shows in
                # most of them.
                shares[spot] = fits[spot] * (common / own @ self._in_a_spot)
            self._cache["shares"] = {spot: rows / rows.sum() for spot, rows in shares.items()}
        return self._cache["shares"]


class StrongPlay(Beliefs):
    """A strong player without a leak, who plays like one of the known strong strategies."""

    def __init__(self, model: LeakModel):
        self.model = model

    def chances(self, state, seat, weights):
        return self.model.by_step(state, seat, leaks=False)[hand_steps(state.board)]
