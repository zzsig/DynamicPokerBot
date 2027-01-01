"""The model that recognizes a common type of player within a few hands. See `TypeModel`."""

import numpy as np

from pokerbot.adapting.beliefs import (
    Beliefs, HandReader, LearningSettings, shown_chance, softmax, step_chances,
)
from pokerbot.adapting.player_types import (
    LEAKS, SAMPLES, SPOTS, STEPS, hand_steps, kind_of, player_types, size_bin, spot_of, steps_of,
    taste_chances,
)
from pokerbot.adapting.rates import Prior
from pokerbot.game.cards import COMBOS
from pokerbot.game.public import HandRecord, PublicState
from pokerbot.game.table import STACK


class TypeModel(Beliefs):
    """Which type of `player_types` the opponent is and, within each type, which habits they have.

    What a type expects in one spot follows from its habits there, weighed by how well they explain
    what was seen. How well its expectations come true decides how likely the type is. So a few
    hands in some spots are enough to expect something in all others.

    In the sums written with `einsum`, t stands for a type, h for a set of habits (or for the
    baseline type, a leak), a for an action, x and s for a step of strength, k for a taste in bet
    sizes and z for a size.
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
        self._leaks = {spot: np.zeros(self.types.strategies * LEAKS) for spot in SPOTS}
        # The same for the sizes that they like to bet (`TASTES`). Here the baseline type has a row
        # too.
        with np.errstate(divide="ignore"):  # some tastes are only for the baseline type
            self._taste_start = np.log(taste_chances(len(common)))
        self._tastes = {spot: np.zeros(self._taste_start.shape) for spot in SPOTS}
        self.seen = 0.0
        self._cache = {}

    @property
    def shares(self) -> np.ndarray:
        """The chance of each type, in the order of `types.names`."""
        return softmax(self._logs)

    def likely(self) -> dict[str, float]:
        """The chance of each type of player, the likeliest first."""
        chances = dict(zip(self.types.names, self.shares.tolist()))
        return dict(sorted(chances.items(), key=lambda item: -item[1]))

    def read(self, history, button, seat, hole, stack=STACK):
        return TypeReader(self, button, seat, hole, stack).read(history)

    def by_type(self, state: PublicState, seat: int) -> np.ndarray:
        """The three chances (last axis) for each type and hand."""
        return self._expected(state, seat)[0][:, hand_steps(state.board)]

    def by_strength(self, state: PublicState, seat: int, strength: np.ndarray) -> np.ndarray:
        """The three chances, along a new last axis, for hands of any strengths.

        This is for spots after the flop, because before it people don't rank hands by strength. It
        is for an opponent who is of one of the types. If they are close to the baseline instead,
        they act about at `near_rates`. The last of `shares` is the chance of that.
        """
        rules = self._expected(state, seat)[0][:-1]
        # Not taken from `shares`, which can all be 0 for the weak types after a long session.
        return np.einsum("t,txa->xa", softmax(self._logs[:-1]), rules)[steps_of(strength)]

    def near_rates(self, state: PublicState, seat: int) -> np.ndarray:
        """How often the opponent folds, plays passively and raises if close to the baseline."""
        return self._expected(state, seat)[1]

    def _expected(self, state, seat):
        """What each type does by step of strength, and how often the baseline type acts each
        way."""
        kind, size = kind_of(state, seat)
        situation, can_raise = state.situation(seat), state.can_raise(seat)
        key = kind, size, can_raise, situation
        if key not in self._cache:
            spot = spot_of(kind)
            habits = np.array([softmax(row) for row in self._habits[spot]])
            leaks = softmax(self._leaks[spot])
            rules = np.einsum("th,athx->txa", habits, self.types.rules(kind, size, can_raise))
            near = np.einsum("h,ahx->xa", leaks, self.types.near_rules(kind, size, can_raise))
            self._cache[key] = (np.concatenate([rules, near[None]]),
                                leaks @ self.types.near_rates(kind, situation))
        return self._cache[key]

    def bet_sizes(self, state: PublicState, seat: int) -> np.ndarray:
        """How likely a bet or raise has each size, by type and strength, as far as their taste is
        known."""
        kind, size = kind_of(state, seat)
        key = "sizes", kind, size
        if key not in self._cache:
            scores = self._tastes[spot_of(kind)] + self._taste_start
            tastes = np.array([softmax(row) for row in scores])
            self._cache[key] = np.einsum("tk,tksz->tsz", tastes,
                                         self.types.sizes_by_taste(kind, size))
        return self._cache[key]

    def chances(self, state, seat, weights):
        return np.einsum("t,tha->ha", self.shares, self.by_type(state, seat))

    def learn(self, record: HandRecord, decisions) -> None:
        reader = self.read_record(record)
        self._logs = self._logs + np.log(reader.explained(record.shown))
        # Any strong player is a little different from the known ones, and the types of weak player,
        # with their many habits, slowly learn to imitate that. So being weak has to keep showing.
        self._logs[-1] += self.settings.strong_credit
        self._logs -= self._logs.max()
        seat = 1 - record.seat
        for (state, _, action, _), weights in zip(reader.decisions, reader.by_type):
            self._learn_habits(state, seat, action, _strengths(state, weights, record.shown))
        for state, sizes, weights in reader.sizes:
            self._learn_tastes(state, seat, sizes, _strengths(state, weights, record.shown))
        self.seen += len(reader.decisions)
        self._cache = {}

    def _learn_habits(self, state: PublicState, seat: int, action: int,
                      strengths: np.ndarray) -> None:
        """Weigh each type's habits, and the leaks of the baseline type, by how likely they made
        `action`."""
        kind, size = kind_of(state, seat)
        spot, can_raise = spot_of(kind), state.can_raise(seat)
        rules = self.types.rules(kind, size, can_raise)[action]
        self._habits[spot] += np.log(np.einsum("thx,tx->th", rules, strengths[:-1]))
        near = self.types.near_rules(kind, size, can_raise)[action]
        self._leaks[spot] += np.log(near @ strengths[-1])

    def _learn_tastes(self, state: PublicState, seat: int, sizes: slice,
                      strengths: np.ndarray) -> None:
        """Weigh each type's tastes by how likely they made a bet of one of these sizes."""
        kind, size = kind_of(state, seat)
        chances = self.types.sizes_by_taste(kind, size)[..., sizes].sum(axis=-1)
        self._tastes[spot_of(kind)] += np.log(np.einsum("tks,ts->tk", chances, strengths))

    def fade(self, keep: float) -> None:
        self._logs = self._start + keep * (self._logs - self._start)
        for logs in (*self._habits.values(), *self._leaks.values(), *self._tastes.values()):
            logs *= keep
        self.seen *= keep
        self._cache = {}


def _strengths(state: PublicState, weights: np.ndarray, shown) -> np.ndarray:
    """The chance of each step of strength for each type, whose hands have the chances in a row of
    `weights`."""
    steps = hand_steps(state.board)
    return np.array([step_chances(steps, row, shown, STEPS) for row in weights])


class TypeReader(HandReader):
    """Follows the hand once for each type of player.

    A row of `_joint` is a type, and its sum is how well the type explains the hand so far, up to a
    factor shared by all types. `by_type` holds each type's hands before each of `decisions`.
    """

    def __init__(self, beliefs: TypeModel, *hand):
        self._shares = beliefs.shares
        self.by_type = []
        # For each bet or raise after the flop: the state, the sizes it stands for, and each type's
        # hands then.
        self.sizes = []
        super().__init__(beliefs, *hand)

    def explained(self, shown) -> np.ndarray:
        """How well each type explains the hand, with the opponent's cards if they were shown."""
        rows = self._joint.sum(axis=1)
        return rows if shown is None else rows * shown_chance(self._rows(), shown)

    def answers(self, state):
        chances = self.beliefs.by_type(state, self.opponent)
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
            if action.kind == "raise" and self.state.street != "preflop":
                self._saw_size(action.raise_to)

    def _saw_size(self, raise_to: int) -> None:
        """Take in what the size of a bet or raise says about the hand and the type.

        This is not part of the chance in `decisions`, as the other models don't foresee sizes.
        Someone who goes all in might have bet more with more chips, so that stands for its own size
        and all larger ones.
        """
        state, seat = self.state, self.opponent
        size = size_bin(state, seat, raise_to)
        all_in = raise_to - state.bets[seat] == state.stack - state.paid[seat]
        sizes = slice(size, None if all_in else size + 1)
        self.sizes.append((state.copy(), sizes, self._rows()))
        seen = self.beliefs.bet_sizes(state, seat)[..., sizes].sum(axis=-1)
        joint = self._joint * seen[:, hand_steps(state.board)]
        self._keep(joint, self._total(joint))

    def _chances(self, action):
        return self.beliefs.by_type(self.state, self.opponent)[:, :, action]

    def _by_hand(self, joint):
        return self._shares @ joint

    def _total(self, joint):
        return float(self._shares @ joint.sum(axis=1))
