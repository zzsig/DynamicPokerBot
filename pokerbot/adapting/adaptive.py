"""The adapting bot: starts as the baseline strategy and shifts its betting to the opponent.

For each decision it works out what every action is worth against the opponent as learned, and
against a player with the baseline's own habits. It moves only toward an action that gains from the
difference between the two, so faults of the rough value estimate partly cancel, and with nothing
learned the bot plays the baseline exactly. How far it moves grows with the evidence, up to a cap.
"""

from dataclasses import dataclass

import numpy as np

from pokerbot.adapting.beliefs import Beliefs, LearningSettings
from pokerbot.adapting.opponent_model import OpponentModel
from pokerbot.adapting.rates import Prior
from pokerbot.game.boards import board_table
from pokerbot.game.public import HandRecord, PublicState
from pokerbot.game.table import BIG_BLIND, Action, View
from pokerbot.strategies.bot import GtoBot
from pokerbot.strategies.strategy import Decision


@dataclass(frozen=True, slots=True)
class AdaptSettings:
    # With shorter stacks everyone plays differently, and the baseline's usual habits, which every
    # read is compared with, were measured at full stacks. So those hands are neither learned from
    # nor adapted to.
    smallest_stack: int = 50 * BIG_BLIND
    # Solving against the opponent's habits (`exploit`) still wins from them with shorter stacks,
    # down to this one. It uses what was learned with longer ones.
    smallest_solved: int = 10 * BIG_BLIND
    # Solving uses habits only with more trust than this. With less it would hardly change the plan,
    # but it splits its work over two steps, so it would play worse than plain solving and take
    # longer.
    smallest_trust: float = 0.05
    # The next two are bold: they win more from weak players than 0.8 and 20 did, but someone who
    # knows exactly how the bot plays wins more from them too (run F in ADAPTIVE.md).
    cap: float = 0.95  # the most probability that may ever move away from the baseline
    evidence_needed: float = 10.0  # decisions seen for half of the cap
    worthwhile: float = 2 * BIG_BLIND  # expected gain, in chips, for half of the move
    # The baseline is trusted to avoid an action for good reason if it plays it less than this.
    rarely: float = 0.05
    # Before the river, a hand that is behind when called loses this much more than its share.
    behind_costs: float = 1.5


@dataclass(frozen=True, slots=True)
class Values:
    chips: np.ndarray  # expected winnings of each action, for the whole hand
    situations: tuple[tuple[str, ...], ...]  # the opponent decisions each action depends on
    pots: tuple[int, ...]  # the pot in which the opponent answers each action, with their call


def action_values(view: View, actions: tuple[Action, ...], beliefs: Beliefs,
                  settings: AdaptSettings = AdaptSettings()) -> Values:
    """What each action earns if `beliefs` are right and both players then check and call."""
    seat, other = view.seat, 1 - view.seat
    reader = beliefs.read(view.history, view.button, seat, view.hole, view.stack)
    past = tuple(seen.state.situation(other) for seen in reader.decisions)
    outcomes = board_table(view.board).outcomes(view.hole)
    chips, situations, pots = [], [], []
    for action in actions:
        consulted, pot = past, view.pot + view.to_call
        if action.kind == "fold":
            value, consulted = -view.contributed[seat], ()
        elif action.kind == "raise":
            after = reader.state.after_raise(seat, action.raise_to)
            value = _raise_value(view, after, reader.answers(after), outcomes, settings)
            consulted, pot = (*past, after.situation(other)), after.pot(other)
        else:
            total = min(view.contributed[seat] + view.to_call, view.contributed[other])
            value = _played_on(view, float(reader.weights @ outcomes), total, settings) * total
        chips.append(value)
        situations.append(consulted)
        pots.append(pot)
    return Values(np.array(chips, dtype=float), tuple(situations), tuple(pots))


def _raise_value(view: View, after: PublicState, answers: np.ndarray, outcomes: np.ndarray,
                 settings: AdaptSettings) -> float:
    """What a raise that leads to `after` earns. `answers` has the chance of each hand with each
    answer.

    The opponent may fold, call, or raise again. If they raise again the bot is taken to fold or to
    call a pot-sized raise, whichever is better.
    """
    folds, calls, raises = answers.T
    total = after.paid[view.seat]
    value = float(folds.sum()) * view.contributed[1 - view.seat]
    called, reraised = float(calls.sum()), float(raises.sum())
    if called:
        result = float(calls @ outcomes) / called
        value += called * _played_on(view, result, total, settings) * total
    if reraised:
        bigger = min(view.stack, 3 * total)
        value += max(-total * reraised, float(raises @ outcomes) * bigger)
    return value


def _played_on(view: View, result: float, total: int, settings: AdaptSettings) -> float:
    """An average showdown result, allowing for the betting still to come once each has put in
    `total`.

    A hand that is behind loses more than its share: it gets bet at, and often gives up.
    """
    if view.street == "river" or total >= view.stack or result >= 0:
        return result
    return max(-1.0, result * (1 + settings.behind_costs))


def shift(baseline: np.ndarray, learned: np.ndarray, usual: np.ndarray, evidence: np.ndarray,
          trust: np.ndarray, settings: AdaptSettings,
          allowed: np.ndarray | None = None) -> np.ndarray:
    """Move probability from the baseline toward the best action against this opponent.

    `learned` and `usual` are each action's value against the learned opponent and against one with
    the baseline's habits. `evidence` and `trust` are for each action too. The total moved is never
    more than `settings.cap`. `allowed` marks the actions it may move toward, all of them by
    default.
    """
    # Actions the baseline mixes should be worth about the same against the usual opponent. The
    # ones it avoids keep their estimated shortfall.
    avoided = 1 - np.minimum(1, baseline / settings.rarely)
    shortfall = np.minimum(0, usual - baseline @ usual) * avoided
    value = learned - usual + shortfall
    best = int(np.argmax(value if allowed is None else np.where(allowed, value, -np.inf)))
    # The action must also look better in itself. Otherwise a weak hand would raise just because
    # raising costs less than usual against this opponent.
    gain = min(float(value[best] - baseline @ value), float(learned[best] - baseline @ learned))
    if gain <= 0 or trust[best] <= 0:
        return baseline
    # Each of the last two parts is 0 with nothing, half with `evidence_needed` or `worthwhile`, and
    # nears 1.
    seen = float(evidence[best])
    move = (settings.cap * trust[best] * seen / (seen + settings.evidence_needed)
            * gain / (gain + settings.worthwhile))
    target = np.zeros(len(baseline))
    target[best] = 1
    return (1 - move) * baseline + move * target


class AdaptiveBot(GtoBot):
    """Plays `strategy`, and learns from each finished hand how to do better against this player.

    Make a new one for each opponent. With `learning=False` the model stays as it is given.
    """

    def __init__(self, strategy, model: OpponentModel, settings: AdaptSettings = AdaptSettings(),
                 learning: bool = True):
        super().__init__(strategy)
        self.model, self.settings, self.learning = model, settings, learning

    @classmethod
    def fresh(cls, strategy, prior: Prior, settings=AdaptSettings(),
              learning_settings=LearningSettings(), **options) -> "AdaptiveBot":
        return cls(strategy, OpponentModel(prior, learning_settings), settings, **options)

    def decide(self, view: View) -> Decision:
        return self.adjust(view, super().decide(view))

    def adjust(self, view: View, base: Decision) -> Decision:
        """The baseline's decision, shifted as far as the evidence about the opponent allows."""
        model = self.model
        if (model.trust_in_pot(view.pot + view.to_call) <= 0 or len(base.actions) < 2
                or view.stack < self.settings.smallest_stack):
            return base
        learned = action_values(view, base.actions, model, self.settings)
        usual = action_values(view, base.actions, model.usual, self.settings)
        evidence = np.array([
            np.mean([model.evidence(name) for name in names]) if names else 0.0
            for names in learned.situations])
        # Folding depends on what the other actions are worth, so it needs the same evidence.
        evidence[evidence == 0] = evidence.max()
        # A raise over a bet starts a big pot, and one step of looking ahead overrates it by far. So
        # the bot never raises over bets more often than the baseline. This covers the button's
        # first raise too, because the small blind still has chips to call (see run D in
        # ADAPTIVE.md).
        allowed = np.array([action.kind != "raise" or not view.to_call for action in base.actions])
        # The opponent answers a bet in a larger pot, where they may not have the habit. So the bot
        # moves toward the bet less, and counts on what it usually wins as far as the habit is in
        # doubt.
        trust = np.array([model.trust_in_pot(pot) for pot in learned.pots])
        expected = usual.chips + trust / trust.max() * (learned.chips - usual.chips)
        probabilities = shift(np.array(base.probabilities), expected, usual.chips, evidence, trust,
                              self.settings, allowed)
        return Decision(base.actions, tuple(probabilities.tolist()), base.source)

    def hand_over(self, record: HandRecord) -> None:
        if self.learning and record.stack >= self.settings.smallest_stack:
            self.model.learn(record)
