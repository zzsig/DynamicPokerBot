"""What one may believe about a player: how likely they act in each way with each hand.

`Beliefs` is the common form of all models of an opponent, and `HandReader` uses one to follow a
hand.
"""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from pokerbot.game.boards import HOLDS, combo_index
from pokerbot.game.cards import COMBOS
from pokerbot.game.public import KIND, HandRecord, PublicState
from pokerbot.game.table import STACK, Action, BoardDealt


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


class Beliefs:
    """Something that can say how likely a player is to act in each way with each hand."""

    def chances(self, state: PublicState, seat: int, weights: np.ndarray) -> np.ndarray:
        """The chance of folding, passive play and raising: one row per hand in COMBOS.

        `weights` says how likely each hand is before this decision, and adds up to 1.
        """
        raise NotImplementedError

    def read(self, history, button: int, seat: int, hole, stack: int = STACK) -> "HandReader":
        """Follow a hand up to the end of `history` as `seat`, whose cards are `hole`."""
        return HandReader(self, button, seat, hole, stack).read(history)

    def read_record(self, record: HandRecord) -> "HandReader":
        return self.read(record.history, record.button, record.seat, record.hole, record.stack)


class Seen(NamedTuple):
    """A decision that the opponent made."""

    state: PublicState
    weights: np.ndarray  # the chance of each hand they could hold before it
    action: int  # FOLD_, PASSIVE_ or RAISE_
    chance: float  # how likely the beliefs made that action


class HandReader:
    """Follows one hand as `seat`, whose cards are `hole`, while it goes on.

    `state` is the betting so far, `weights` the chance of each hand the opponent could hold now,
    and `decisions` what they did so far.
    """

    def __init__(self, beliefs: Beliefs, button: int, seat: int, hole, stack: int = STACK):
        self.beliefs = beliefs
        self.opponent = 1 - seat
        self.history = ()
        self.decisions: list[Seen] = []
        self.state = PublicState(button, stack)
        # How likely the opponent holds each hand and also did what they did, on a scale that
        # changes as we go.
        self._joint = self._start()
        self._remove(hole)

    def read(self, history) -> "HandReader":
        """Take in the events that are new since the last time."""
        for event in history[len(self.history):]:
            if isinstance(event, BoardDealt):
                self._remove(event.cards)
            elif event.seat == self.opponent:
                self._opponent_acted(event.action)
            self.state.apply(event)
        self.history = tuple(history)
        return self

    def answers(self, state: PublicState) -> np.ndarray:
        """The chance of each hand together with each action, if the opponent now faced `state`."""
        return self.weights[:, None] * self.beliefs.chances(state, self.opponent, self.weights)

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
        self.decisions.append(Seen(self.state.copy(), self.weights, action, chance))
        self._keep(joint, chance)

    def _keep(self, joint: np.ndarray, total: float) -> None:
        self._joint = joint / total
        self.weights = self._by_hand(self._joint)

    # What differs in `TypeReader`, which follows every imagined player at once.

    def _start(self) -> np.ndarray:
        return np.ones(len(COMBOS))

    def _chances(self, action: int) -> np.ndarray:
        return self.beliefs.chances(self.state, self.opponent, self.weights)[:, action]

    def _by_hand(self, joint: np.ndarray) -> np.ndarray:
        return joint

    def _total(self, joint: np.ndarray) -> float:
        return float(joint.sum())


def shown_chance(weights: np.ndarray, shown):
    """The chance of the shown cards. No model is good enough to call a hand impossible.

    The last axis of `weights` holds the hands.
    """
    return 0.9 * weights[..., combo_index(shown)] + 0.1 / len(COMBOS)


def step_chances(steps: np.ndarray, weights: np.ndarray, shown, count: int) -> np.ndarray:
    """The chance of each step of strength. If the hand was shown, it is known and not just likely.

    `steps` says for each hand which of the `count` steps it is on.
    """
    if shown is None:
        return np.bincount(steps, weights=weights, minlength=count)
    known = np.zeros(count)
    known[steps[combo_index(shown)]] = 1
    return known


def softmax(log_weights: np.ndarray) -> np.ndarray:
    """The chances that belong to these log weights. They add up to 1."""
    weights = np.exp(log_weights - log_weights.max())
    return weights / weights.sum()
