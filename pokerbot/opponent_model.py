"""What the bot believes about one opponent, learned only from what a player can see.

Three models learn side by side:

- `TypeModel` weighs a few hundred imagined players, most of them of a common weak type, by how well
  each explains what was seen. It has an idea of the opponent within a few hands.
- `LeakModel` starts from strong play and looks for a leak: folding or raising more or less often than a
  strong player would with the same hands. It suits a player close to the baseline with a leak.
- `StrengthModel` looks for the hand strengths at which the opponent folds and raises, and how
  often they ignore their cards. It suits a player who follows simple rules of their own, and it
  carries what it learns from one situation to all others.

The last two know nothing about types of player, so they start slower, but no player is too odd for
them. `OpponentModel` keeps score of how well each model predicts the opponent, compared with the
prior, and uses the best one, with a head start for `TypeModel`. Old evidence fades, so the model can
follow a change of style.
"""

import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pokerbot.boards import HOLDS, BoardTable, board_table, combo_index
from pokerbot.cards import COMBOS
from pokerbot.player_types import (BLIND, SAMPLES, SPOTS, STEPS, hand_steps, kind_of, player_types,
                                   size_bin, spot_of, steps_of, taste_chances)
from pokerbot.public import FOLD_, KIND, PASSIVE_, RAISE_, HandRecord, PublicState, price
from pokerbot.table import STACK, Action, BoardDealt

GROUPS = ("free", "facing a bet")
# The candidate shares of raises, and of calls, made without regard to the cards.
LOOSENESS = (0.1, 0.35, 0.65, 0.95)
SMALLEST_RATE = 0.005
PLENTY = 1e6  # so many decisions that `evidence` holds nothing back
# A habit holds in every pot, or only in pots of up to one of these sizes (in chips, with the bet to call).
POTS = (500, 700, 1000, 1400, 2000, 2800, 4000, 5600)
# The starting chance that it holds in every pot, for each model. The sizes share the rest equally. Real people who
# are read by the types keep their habits in big pots: 1 fits them best, and less than 0.88 does not fit (see "All
# in against someone who calls too much in small pots" in ADAPTIVE.md). For a leak that is not clear, and someone
# who otherwise plays well may well play better, or stop pretending, when it gets expensive.
EVERY_POT = {"types": 0.98, "leaks": 0.5, "strength": 0.5}
BINS = 20  # hand strengths, from 0 to 1, are rounded to this many steps by `StrengthModel`


@dataclass(frozen=True, slots=True)
class LearningSettings:
    strength_share: float = 0.3  # how much a decision adds to the strength model's `evidence`
    memory_hands: float = 1000.0  # evidence this old counts about a third
    trust_memory: float = 100.0  # decisions over which predictions are judged
    trust_needed: float = 3.0  # predictive gain (in nats) for full trust
    strong_margin: float = 4.0  # how much better than strong play it has to predict a strong player
    strong_memory: float = 400.0  # decisions over which that is judged
    surprise: float = 4.0  # predictive loss that means the opponent has changed
    near_baseline: float = 0.25  # the starting chance of a player close to the baseline
    strong_credit: float = 0.02  # added each hand (in nats) for a player close to the baseline
    type_head_start: float = 2.0  # predictive gain (in nats) that the type model starts with


def legal_mask(situation: str) -> np.ndarray:
    return np.array([" free" not in situation, True, "all-in" not in situation], dtype=float)


def group(situation: str) -> str:
    """Situations in one group share evidence: a habit in one hints at the same in others."""
    return "free" if " free" in situation else "facing a bet"


def normalize(rates: np.ndarray, mask: np.ndarray) -> np.ndarray:
    rates = np.maximum(rates, SMALLEST_RATE) * mask
    return rates / rates.sum()


class Beliefs:
    """Something that can say how likely a player is to act in each way with each hand."""

    def chances(self, state: PublicState, seat: int, weights: np.ndarray,
                table: BoardTable) -> np.ndarray:
        """The chance of folding, passive play and raising: one row per hand in COMBOS.

        `weights` says how likely each hand is before this decision, and adds up to 1.
        """
        raise NotImplementedError

    def read(self, history, button: int, seat: int, hole, stack: int = STACK) -> "HandReader":
        """Follow a hand up to the end of `history` as `seat`, whose cards are `hole`."""
        return HandReader(self, button, seat, hole, stack).read(history)


class HandReader:
    """Follows one hand as `seat`, whose cards are `hole`, while it goes on.

    `weights` is the chance of each hand the opponent could hold now. `decisions` lists (state,
    weights before, action, chance of the action) for each of the opponent's decisions so far.
    """

    def __init__(self, beliefs: Beliefs, button: int, seat: int, hole, stack: int = STACK):
        self.beliefs = beliefs
        self.hand = button, seat, tuple(hole), stack
        self.history = ()
        self.decisions = []
        self._state = PublicState(button, stack)
        self._joint = self._start()
        self._remove(hole)

    def read(self, history) -> "HandReader":
        """Take in the events that are new since the last time."""
        for event in history[len(self.history):]:
            if isinstance(event, BoardDealt):
                self._remove(event.cards)
            elif event.seat != self.hand[1]:
                self._opponent_acted(event.action)
            self._state.apply(event)
        self.history = tuple(history)
        return self

    def answers(self, state: PublicState, table: BoardTable) -> np.ndarray:
        """The chance of each hand together with each action, if the opponent now faced `state`."""
        return self.weights[:, None] * self.beliefs.chances(state, 1 - self.hand[1], self.weights,
                                                            table)

    def _remove(self, cards) -> None:
        joint = self._joint
        for card in cards:
            joint = np.where(HOLDS[card], 0, joint)
        self._keep(joint, self._total(joint))

    def _opponent_acted(self, act: Action) -> None:
        action = KIND[act.kind]
        joint = self._joint * self._chances(action)
        chance = self._total(joint)
        if chance <= 0:
            # A fold when checking is free is legal but senseless, so no belief expects it.
            # It ends the hand and says nothing about the cards.
            return
        self.decisions.append((self._state.copy(), self.weights, action, chance))
        self._keep(joint, chance)

    def _keep(self, joint: np.ndarray, total: float) -> None:
        self._joint = joint / total
        self.weights = self._by_hand(self._joint)

    # What differs in `TypeReader`, which follows every imagined player at once.

    def _start(self) -> np.ndarray:
        return np.ones(len(COMBOS))

    def _chances(self, action: int) -> np.ndarray:
        return self.beliefs.chances(self._state, 1 - self.hand[1], self.weights,
                                    board_table(self._state.board))[:, action]

    def _by_hand(self, joint: np.ndarray) -> np.ndarray:
        return joint

    def _total(self, joint: np.ndarray) -> float:
        return float(joint.sum())


def follow(beliefs: Beliefs, history, button: int, seat: int, hole, stack: int = STACK):
    """The `weights` and `decisions` of a `HandReader` at the end of `history`."""
    reader = beliefs.read(history, button, seat, hole, stack)
    return reader.weights, reader.decisions


def shown_chance(weights: np.ndarray, shown):
    """The chance of the shown cards. No model is good enough to call a hand impossible.

    The last axis of `weights` holds the hands.
    """
    return 0.9 * weights[..., combo_index(shown)] + 0.1 / len(COMBOS)


def habit_chances(weights, order, rates, bluff: float, loose: float) -> np.ndarray:
    """The chance of folding, passive play and raising for each hand, one row per hand.

    A share `bluff` of raises is spread over all hands, and the rest go to the strongest. Of
    the hands left, a share `loose` folds and calls at random and the rest fold weakest first.
    Averaged over `weights`, the result matches `rates` exactly.
    """
    w = weights[order]
    w = w / w.sum()
    safe = np.where(w > 0, w, 1.0)
    fold, _, up = rates
    high = np.cumsum(w)
    top = np.clip(high - (1 - up), 0, w) / safe
    raising = (1 - bluff) * top + bluff * up
    rest = w * (1 - raising)
    share = fold / (1 - up)
    low = np.cumsum(rest) - rest
    bottom = np.clip(share * rest.sum() - low, 0, rest) / np.where(rest > 0, rest, 1.0)
    folding = (1 - raising) * ((1 - loose) * bottom + loose * share)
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

    def chances(self, state, seat, weights, table):
        return habit_chances(weights, table.order, self.rates(state.situation(seat)),
                             self.bluff, self.loose)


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
    weights = np.exp(log_weights - log_weights.max())
    weights /= weights.sum()
    values = np.array(LOOSENESS)
    return float(weights.sum(axis=1) @ values), float(weights.sum(axis=0) @ values)


class _Style(RateBeliefs):
    """The same rates with another way of choosing hands."""

    def __init__(self, beliefs: RateBeliefs, bluff: float, loose: float):
        self.rates, self.bluff, self.loose = beliefs.rates, bluff, loose


def style_likelihood(beliefs: RateBeliefs, record: HandRecord) -> np.ndarray:
    """The log chance of the shown cards for each (bluff, loose) pair."""
    return np.array([[
        math.log(shown_chance(follow(_Style(beliefs, bluff, loose), record.history,
                                     record.button, record.seat, record.hole, record.stack)[0],
                              record.shown))
        for loose in LOOSENESS] for bluff in LOOSENESS])


def leaking(folds: float, raises: float) -> np.ndarray:
    """What a leak makes of a strong player's actions: a row for each action after it, a column for each before.

    With `folds` or `raises` below 1 the player keeps that share of those actions and plays passively instead of
    the rest. Above 1 it is the other way round: at 4 they keep a quarter of their passive play and fold or
    raise instead of the rest. The share is the same with every hand.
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

    How often someone acts in some way does not show a leak by itself, because it also depends on their
    hands. Someone who raises too seldom still holds strong hands after a check or a call, so later they fold
    less than usual without calling too much. So each leak is weighed by how likely it makes every action
    with the hands that the player could hold then.

    The button's first action before the flop is taken as a matter of style. Strong players differ there the
    most, and nobody can answer a mistake before it is made. So how often they fold or raise then only says
    which hands they go on with, and nothing about leaks elsewhere.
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
        self._leaking = {(can_fold, can_raise): np.array([
            leaking(folds if can_fold else 1.0, raises if can_raise else 1.0) for folds, raises in leaks])
            for can_fold in (False, True) for can_raise in (False, True)}
        none = (leaks == 1).all(axis=1).astype(float)
        likely = np.exp(-(np.log(leaks) ** 2).sum(axis=1) / (2 * self.SPREAD ** 2))
        likely *= np.where((leaks == 1).any(axis=1), self.ONE_KIND, 1.0) * (1 - none)
        likely /= likely.sum()
        self._start = (1 - self.LEAKY) * none + self.LEAKY * likely
        # The chance of each leak in a spot (column) for each leak that shows in most spots (row).
        self._local = (self.SAME * np.eye(len(leaks)) + self.SOUND * none
                       + (1 - self.SAME - self.SOUND) * (none + likely) / 2)
        # Log weights of the leaks in each spot, one row for each strong strategy.
        self._logs = {spot: np.zeros((self.types.strategies, len(leaks))) for spot in SPOTS}
        self._cache = {}

    def evidence(self, situation: str) -> float:
        # Leaks are taken to be small or absent until they show, so nothing else speaks for holding back.
        return PLENTY

    def leak(self, state: PublicState, seat: int) -> np.ndarray:
        """What the opponent's leaks probably make of a strong player's actions, in the form of `leaking`."""
        spot, change, _ = self._here(state, seat)
        return np.einsum("kg,gab->ab", self._shares()[spot], change)

    def by_step(self, state: PublicState, seat: int, leaks: bool = True) -> np.ndarray:
        """The three chances for each step of strength, with their leaks or as if they had none.

        Without leaks they play like the known strong strategies, each weighed by how well it explains them,
        and only their first action of a hand keeps its own style.
        """
        key = (*kind_of(state, seat), state.can_raise(seat), leaks)
        if key not in self._cache:
            spot, change, strong = self._here(state, seat)
            shares = self._shares()[spot]
            self._cache[key] = (np.einsum("kg,gab,bkx->xa", shares, change, strong, optimize=True)
                                if leaks or spot == BLIND else
                                np.einsum("k,akx->xa", shares.sum(axis=1), strong))
        return self._cache[key]

    def chances(self, state, seat, weights, table):
        return self.by_step(state, seat)[hand_steps(state.board)]

    def learn(self, record: HandRecord, decisions) -> None:
        for state, weights, action, _ in decisions:
            spot, change, strong = self._here(state, 1 - record.seat)
            strengths = _strengths(hand_steps(state.board), weights, record.shown, STEPS)
            self._logs[spot] += np.log(np.einsum("gb,bkx,x->kg", change[:, action], strong, strengths,
                                                 optimize=True))
        self._cache = {}

    def fade(self, keep: float) -> None:
        for logs in self._logs.values():
            logs *= keep
        self._cache = {}

    def _here(self, state, seat):
        """The spot, what each leak changes there, and what each strong strategy does by step of strength."""
        kind, size = kind_of(state, seat)
        can_raise = state.can_raise(seat)
        return (spot_of(kind), self._leaking[state.to_call(seat) > 0, can_raise],
                self.types.strong_rules(kind, size, can_raise))

    def _shares(self) -> dict[str, np.ndarray]:
        """The chance of each strong strategy (row) and leak in each spot."""
        if "shares" not in self._cache:
            fits = {spot: np.exp(logs - logs.max()) for spot, logs in self._logs.items()}
            # How well each leak explains a spot if it is the one that shows in most spots. The first action of a
            # hand has nothing to do with that.
            local = {spot: self._local @ fit.sum(axis=0) for spot, fit in fits.items() if spot != BLIND}
            common = _softmax(np.log(self._start) + sum(np.log(row) for row in local.values()))
            shares = {spot: fits[spot] * (common / local[spot] @ self._local) for spot in local}
            shares[BLIND] = fits[BLIND] * self._start
            self._cache["shares"] = {spot: rows / rows.sum() for spot, rows in shares.items()}
        return self._cache["shares"]


def _step(strengths, cut) -> np.ndarray:
    """Close to 0 below `cut` and close to 1 above it."""
    return 1 / (1 + np.exp(np.clip((cut - strengths) / 0.02, -50, 50)))


class StrengthModel(Beliefs):
    """A belief over simple rules: raise above one strength, fold below another.

    The fold limit may rise with the price of calling. Part of the time the player raises, or
    folds and calls, without regard to the cards. Every combination of the values below is a
    candidate, weighted by how well it explains what was seen. Strength is the share of possible
    hands this one is better than, as in `BoardTable`.
    """

    RAISE_ABOVE = (0.5, 0.6, 0.7, 0.8, 0.87, 0.93, 0.97, 1.2)
    RANDOM_RAISES = (0.01, 0.1, 0.25, 0.45)
    FOLD_BELOW = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    PRICE_EFFECT = (0.0, 0.3, 0.6)
    RANDOM_FOLDS = (0.02, 0.2, 0.5)  # and as many random calls

    def __init__(self, settings: LearningSettings = LearningSettings()):
        self.settings = settings
        self._middle = (np.arange(BINS) + 0.5) / BINS
        self._raising = np.array([random + (1 - random) * _step(self._middle, cut)
                                  for cut in self.RAISE_ABOVE for random in self.RANDOM_RAISES])
        self._fold_rules = [(cut, slope, random) for cut in self.FOLD_BELOW
                            for slope in self.PRICE_EFFECT for random in self.RANDOM_FOLDS]
        self._folding = {}
        # Log weights: raise rules without a bet to call, and raise x fold rules with one.
        self._free = np.zeros(len(self._raising))
        self._facing = np.zeros((len(self._raising), len(self._fold_rules)))
        self.seen = dict.fromkeys(GROUPS, 0.0)
        self._cache = {}

    def evidence(self, situation: str) -> float:
        return self.settings.strength_share * self.seen[group(situation)]

    def _fold_table(self, cost: float) -> np.ndarray:
        """The chance that each fold rule folds each strength, if it does not raise."""
        if cost not in self._folding:
            self._folding[cost] = np.array([
                random / 2 + (1 - random) * (1 - _step(self._middle, cut + slope * cost))
                for cut, slope, random in self._fold_rules])
        return self._folding[cost]

    def _by_strength(self, situation: str, cost: float) -> np.ndarray:
        """The three chances for each step of strength, averaged over the rules."""
        key = legal_mask(situation).tobytes(), cost
        if key not in self._cache:
            free, can_raise = " free" in situation, "all-in" not in situation
            rules = _softmax(self._free if free else self._facing)
            raise_rules = rules if free else rules.sum(axis=1)
            up = raise_rules @ self._raising if can_raise else np.zeros(BINS)
            if free:
                fold = np.zeros(BINS)
            elif can_raise:
                fold = np.einsum("rf,rs,fs->s", rules, 1 - self._raising,
                                 self._fold_table(cost), optimize=True)
            else:
                fold = rules.sum(axis=0) @ self._fold_table(cost)
            self._cache[key] = np.stack([fold, 1 - fold - up, up], axis=1)
        return self._cache[key]

    def chances(self, state, seat, weights, table):
        return self.by_strength(state, seat, table.strength)

    def by_strength(self, state, seat, strength: np.ndarray) -> np.ndarray:
        """The three chances, along a new last axis, for hands of any strengths."""
        return self._by_strength(state.situation(seat), _rounded_price(state, seat))[
            _bins(strength)]

    def learn(self, record: HandRecord, decisions) -> None:
        for state, weights, action, _ in decisions:
            situation = state.situation(1 - record.seat)
            bins = _bins(board_table(state.board).strength)
            self._learn_action(situation, _rounded_price(state, 1 - record.seat), action,
                               _strengths(bins, weights, record.shown, BINS))
            self.seen[group(situation)] += 1
        self._cache = {}

    def _learn_action(self, situation, cost, action, strengths) -> None:
        can_raise = "all-in" not in situation
        raising = self._raising if can_raise else np.zeros_like(self._raising)
        if " free" in situation:
            up = raising @ strengths
            self._free += np.log(up if action == RAISE_ else 1 - up)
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


def _strengths(steps: np.ndarray, weights: np.ndarray, shown, count: int) -> np.ndarray:
    """The chance of each step of strength. If the hand was shown, it is known and not just likely.

    `steps` says for each hand which of the `count` steps it is on.
    """
    if shown is None:
        return np.bincount(steps, weights=weights, minlength=count)
    known = np.zeros(count)
    known[steps[combo_index(shown)]] = 1
    return known


def _bins(strength: np.ndarray) -> np.ndarray:
    return np.minimum((strength * BINS).astype(int), BINS - 1)


def _rounded_price(state: PublicState, seat: int) -> float:
    return round(20 * price(state, seat)) / 20


class TypeModel(Beliefs):
    """Which type of `player_types` the opponent is and, within each type, which habits they have.

    What a type expects in one spot follows from its habits there, weighed by how well they explain what
    was seen. How well its expectations come true decides how likely the type is. So a few hands in some
    spots are enough to expect something in all others.
    """

    def __init__(self, prior: Prior, settings: LearningSettings = LearningSettings()):
        self.settings = settings
        self.types = player_types(prior)
        near = settings.near_baseline
        common = self.types.common
        self._start = np.log([*(1 - near) * common / common.sum(), near])
        self._logs = self._start.copy()  # log weights of the types, the baseline's last
        # Log weights of the habits in each spot, one row for each type.
        self._habits = {spot: np.zeros((len(common), SAMPLES)) for spot in SPOTS}
        self._leaks = {spot: np.zeros(len(self.types._leaks[spot])) for spot in SPOTS}
        # The same for the sizes that they like to bet (`TASTES`). Here the baseline type has a row too.
        with np.errstate(divide="ignore"):  # some tastes are only for the baseline type
            self._taste_start = np.log(taste_chances(len(common)))
        self._tastes = {spot: np.zeros(self._taste_start.shape) for spot in SPOTS}
        self.seen = 0.0
        self._cache = {}

    @property
    def shares(self) -> np.ndarray:
        """The chance of each type, in the order of `types.names`."""
        return _softmax(self._logs)

    def likely(self) -> dict[str, float]:
        """The chance of each type of player, the likeliest first."""
        chances = dict(zip(self.types.names, self.shares.tolist()))
        return dict(sorted(chances.items(), key=lambda item: -item[1]))

    def evidence(self, situation: str) -> float:
        # Before a habit is seen, the types say how people usually act, which was counted. So nothing
        # speaks for holding back, apart from the chance that the opponent is near the baseline. That
        # is in `OpponentModel.trust`.
        return PLENTY

    def read(self, history, button, seat, hole, stack=STACK):
        return TypeReader(self, button, seat, hole, stack).read(history)

    def by_type(self, state: PublicState, seat: int, weights: np.ndarray,
                table: BoardTable) -> np.ndarray:
        """The three chances (last axis) for each type and hand.

        `weights` says how likely each type (row) is to hold each hand.
        """
        return self._expected(state, seat)[0][:, hand_steps(state.board)]

    def by_strength(self, state: PublicState, seat: int, strength: np.ndarray) -> np.ndarray:
        """The three chances, along a new last axis, for hands of any strengths.

        This is for spots after the flop, because before it people don't rank hands by strength. It is for
        an opponent who is of one of the types. If they are close to the baseline instead, they act about at
        `near_rates`. The last of `shares` is the chance of that.
        """
        rules = self._expected(state, seat)[0][:-1]
        # Not taken from `shares`, which can all be 0 for the weak types after a long session.
        return np.einsum("t,txa->xa", _softmax(self._logs[:-1]), rules)[steps_of(strength)]

    def near_rates(self, state: PublicState, seat: int) -> np.ndarray:
        """How often the opponent folds, plays passively and raises if close to the baseline."""
        return self._expected(state, seat)[1]

    def _expected(self, state, seat):
        """What each type does by step of strength, and how often the baseline type acts each way."""
        kind, size = kind_of(state, seat)
        situation, can_raise = state.situation(seat), state.can_raise(seat)
        key = kind, size, can_raise, situation
        if key not in self._cache:
            spot = spot_of(kind)
            habits = np.array([_softmax(row) for row in self._habits[spot]])
            leaks = _softmax(self._leaks[spot])
            rules = np.einsum("th,athx->txa", habits, self.types.rules(kind, size, can_raise))
            near = np.einsum("h,ahx->xa", leaks, self.types.near_rules(kind, size, can_raise))
            self._cache[key] = (np.concatenate([rules, near[None]]),
                                leaks @ self.types.near_rates(kind, situation))
        return self._cache[key]

    def bet_sizes(self, state: PublicState, seat: int) -> np.ndarray:
        """How likely a bet or raise has each size, by type and strength, as far as their taste is known."""
        kind, size = kind_of(state, seat)
        key = "sizes", kind, size
        if key not in self._cache:
            tastes = np.array([_softmax(row) for row in self._tastes[spot_of(kind)] + self._taste_start])
            self._cache[key] = np.einsum("tk,tksz->tsz", tastes, self.types.sizes_by_taste(kind, size))
        return self._cache[key]

    def chances(self, state, seat, weights, table):
        everyone = np.tile(weights, (len(self._logs), 1))
        return np.einsum("t,tha->ha", self.shares, self.by_type(state, seat, everyone, table))

    def learn(self, record: HandRecord, decisions) -> None:
        reader = self.read(record.history, record.button, record.seat, record.hole, record.stack)
        self._logs = self._logs + np.log(reader.explained(record.shown))
        # Any strong player is a little different from the known ones, and the types of weak player,
        # with their many habits, slowly learn to imitate that. So being weak has to keep showing.
        self._logs[-1] += self.settings.strong_credit
        self._logs -= self._logs.max()
        seat = 1 - record.seat
        for (state, _, action, _), weights in zip(reader.decisions, reader.by_type):
            kind, size = kind_of(state, seat)
            spot, steps = spot_of(kind), hand_steps(state.board)
            strengths = np.array([_strengths(steps, row, record.shown, STEPS) for row in weights])
            can_raise = state.can_raise(seat)
            rules = self.types.rules(kind, size, can_raise)[action]
            self._habits[spot] += np.log(np.einsum("thx,tx->th", rules, strengths[:-1]))
            near = self.types.near_rules(kind, size, can_raise)[action]
            self._leaks[spot] += np.log(near @ strengths[-1])
        for state, sizes, rows in reader.sizes:
            kind, steps = kind_of(state, seat), hand_steps(state.board)
            strengths = np.array([_strengths(steps, row, record.shown, STEPS) for row in rows])
            seen = self.types.sizes_by_taste(*kind)[..., sizes].sum(axis=-1)
            self._tastes[spot_of(kind[0])] += np.log(np.einsum("tks,ts->tk", seen, strengths))
        self.seen += len(reader.decisions)
        self._cache = {}

    def fade(self, keep: float) -> None:
        self._logs = self._start + keep * (self._logs - self._start)
        for logs in (*self._habits.values(), *self._leaks.values(), *self._tastes.values()):
            logs *= keep
        self.seen *= keep
        self._cache = {}


class StrongPlay(Beliefs):
    """A strong player without a leak, who plays like one of the known strong strategies."""

    def __init__(self, model: LeakModel):
        self.model = model

    def chances(self, state, seat, weights, table):
        return self.model.by_step(state, seat, leaks=False)[hand_steps(state.board)]


class TypeReader(HandReader):
    """Follows the hand once for each type of player.

    A row of `_joint` is a type, and its sum is how well the type explains the hand so far, up to a
    factor shared by all types. `by_type` holds each type's hands before each of `decisions`.
    """

    def __init__(self, beliefs: TypeModel, *hand):
        self._shares = beliefs.shares
        self.by_type = []
        # For each bet or raise after the flop: the state, the sizes it stands for, and each type's hands once it bets.
        self.sizes = []
        super().__init__(beliefs, *hand)

    def explained(self, shown) -> np.ndarray:
        """How well each type explains the hand, with the opponent's cards if they were shown."""
        rows = self._joint.sum(axis=1)
        return rows if shown is None else rows * shown_chance(self._rows(), shown)

    def answers(self, state, table):
        chances = self.beliefs.by_type(state, 1 - self.hand[1], self._rows(), table)
        return np.einsum("t,th,tha->ha", self._shares, self._joint, chances)

    def _rows(self) -> np.ndarray:
        return self._joint / self._joint.sum(axis=1, keepdims=True)

    def _start(self):
        return np.ones((len(self._shares), len(COMBOS)))

    def _opponent_acted(self, action):
        before, count = self._rows(), len(self.decisions)
        super()._opponent_acted(action)
        if len(self.decisions) > count:
            self.by_type.append(before)
            if action.kind == "raise" and self._state.street != "preflop":
                self._saw_size(action.raise_to)

    def _saw_size(self, raise_to: int) -> None:
        """Take in what the size of a bet or raise says about the hand and the type.

        This is not part of the chance in `decisions`, as the other models don't foresee sizes. Someone who
        goes all in might have bet more with more chips, so that stands for its own size and all larger ones.
        """
        state, seat = self._state, 1 - self.hand[1]
        size = size_bin(state, seat, raise_to)
        all_in = raise_to - state.bets[seat] == state.stack - state.paid[seat]
        sizes = slice(size, None if all_in else size + 1)
        self.sizes.append((state.copy(), sizes, self._rows()))
        seen = self.beliefs.bet_sizes(state, seat)[..., sizes].sum(axis=-1)
        joint = self._joint * seen[:, hand_steps(state.board)]
        self._keep(joint, self._total(joint))

    def _chances(self, action):
        return self.beliefs.by_type(self._state, 1 - self.hand[1], self._rows(),
                                    board_table(self._state.board))[:, :, action]

    def _by_hand(self, joint):
        return self._shares @ joint

    def _total(self, joint):
        return float(self._shares @ joint.sum(axis=1))


class OpponentModel(Beliefs):
    """The learned models of one opponent, and how far they can be trusted."""

    def __init__(self, prior: Prior, settings: LearningSettings = LearningSettings()):
        self.prior, self.settings = prior, settings
        self.models = {"types": TypeModel(prior, settings), "leaks": LeakModel(prior),
                       "strength": StrengthModel(settings)}
        # How much better than the prior each model has predicted lately, in nats.
        self.gains = dict.fromkeys(self.models, 0.0) | {"types": settings.type_head_start}
        self.strong_play = StrongPlay(self.models["leaks"])
        # How much better than strong play without a leak, over a longer time.
        self.over_strong = {"leaks": 0.0, "strength": 0.0}
        # The same for every model by the size of the pot. See `_compare_pots`.
        self.by_pot = {name: np.zeros(len(POTS) + 1) for name in self.models}
        self.hands = 0
        self.resets = 0  # how often a wrong read was dropped

    @property
    def usual(self) -> Beliefs:
        """The player with nothing to gain from that the best model's read is compared with.

        A read with a leak is compared with the same strong play without it, so that nothing else differs.
        """
        return self.strong_play if self.best == "leaks" else self.prior

    @property
    def best(self) -> str:
        """The model that has predicted this opponent best.

        If that is the type model, and it takes them for a strong player, there is nothing to gain by
        it. Then another model that is trusted, because it found a large leak, goes first.
        """
        best = max(self.gains, key=self.gains.get)
        if best == "types" and self.models["types"].shares[-1] > 0.5:
            other = max(("leaks", "strength"), key=self.gains.get)
            if self._trust_in(other) > self._trust_in("types"):
                return other
        return best

    @property
    def trust(self) -> float:
        """0 to 1: how far to go by the best model."""
        return self._trust_in(self.best)

    def trust_in_pot(self, pot: int) -> float:
        """As `trust`, for a decision in a pot of this many chips, counting the bet to call.

        Someone may show a habit only while it is cheap, for example to mislead. So the habit has to predict
        better than strong play in large pots too. It is taken to hold up to some size, which is learned, or
        in every pot. So the trust never grows with the pot.
        """
        logs, every = np.cumsum(self.by_pot[self.best]), EVERY_POT[self.best]
        logs[:-1] += math.log((1 - every) / len(POTS))
        logs[-1] += math.log(every)
        return self.trust * float(_softmax(logs)[np.searchsorted(POTS, pot):].sum())

    def _trust_in(self, name: str) -> float:
        """The type model says so itself, by how unlikely it finds a player close to the baseline.

        The others are trusted once they have predicted this opponent better than the prior. But they do
        that against any strong player whose strategy is not the bot's own, and shifting for such a
        difference only costs. So if the opponent seems strong, the others also have to predict them
        better than strong play without a leak does.
        """
        types = self.models["types"]
        strong = float(types.shares[-1])
        if name == "types":
            return 1 - strong if types.seen else 0.0
        settings = self.settings
        shown = self.gains[name] / settings.trust_needed
        leak = (self.over_strong[name] - settings.strong_margin) / settings.trust_needed
        return min(1.0, max(0.0, shown), 1 - strong * (1 - min(1.0, max(0.0, leak))))

    def chances(self, state, seat, weights, table):
        return self.models[self.best].chances(state, seat, weights, table)

    def read(self, history, button, seat, hole, stack=STACK):
        return self.models[self.best].read(history, button, seat, hole, stack)

    def evidence(self, situation: str) -> float:
        return self.models[self.best].evidence(situation)

    def learn(self, record: HandRecord) -> None:
        """Take in one finished hand."""
        self.hands += 1
        usual, strong = (_scores(beliefs, record)[0] for beliefs in (self.prior, self.strong_play))
        decisions = {}
        for name, model in self.models.items():
            model.fade(math.exp(-1 / self.settings.memory_hands))
            # Judge all predictions first, and only then learn from the hand.
            scores, decisions[name] = _scores(model, record)
            if name in self.over_strong:
                self.over_strong[name] = _add_up(self.over_strong[name], scores - strong,
                                                 self.settings.strong_memory)
            self._compare_pots(name, 1 - record.seat, decisions[name])
            self._judge(name, scores - usual)
        for name, model in self.models.items():
            model.learn(record, decisions[name])

    def _compare_pots(self, name: str, seat: int, decisions) -> None:
        """Take in how much better than strong play the model foresaw each of the opponent's actions.

        Both go by the hands that the model expected before it, so only this one action counts. Someone with a
        habit in small pots holds other hands in large ones, which the model is right about.
        """
        known = self.by_pot[name]
        for state, weights, action, chance in decisions:
            strong = weights @ self.strong_play.chances(state, seat, weights,
                                                        board_table(state.board))[:, action]
            known *= math.exp(-1 / self.settings.strong_memory)
            known[np.searchsorted(POTS, state.pot(seat))] += math.log(chance / strong)

    def _judge(self, name: str, gains: np.ndarray) -> None:
        self.gains[name] = _add_up(self.gains[name], gains, self.settings.trust_memory)
        if self.gains[name] < -self.settings.surprise:
            # The opponent does not play as learned, or no longer does: mostly start again.
            self.models[name].fade(0.1)
            self.gains[name] = 0.0
            self.by_pot[name] *= 0.1
            if name in self.over_strong:
                self.over_strong[name] = min(0.0, self.over_strong[name])
            self.resets += 1


def _add_up(total: float, gains: np.ndarray, memory: float) -> float:
    """`total` with `gains` added, where what is `memory` decisions old counts about a third."""
    for gain in gains:
        total = total * math.exp(-1 / memory) + float(gain)
    return total


def _scores(beliefs: Beliefs, record: HandRecord):
    """The log chance of each of the opponent's actions and of any shown cards."""
    weights, decisions = follow(beliefs, record.history, record.button, record.seat, record.hole,
                                record.stack)
    chances = [chance for *_, chance in decisions]
    if record.shown is not None:
        chances.append(shown_chance(weights, record.shown))
    return np.log(chances), decisions


def _softmax(values: np.ndarray) -> np.ndarray:
    weights = np.exp(values - values.max())
    return weights / weights.sum()
