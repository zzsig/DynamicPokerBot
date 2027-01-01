"""What the bot believes about one opponent, learned only from what a player can see.

Three models learn side by side:

- `TypeModel` weighs a few hundred imagined players, most of them of a common weak type, by how well
  each explains what was seen. It has an idea of the opponent within a few hands.
- `LeakModel` starts from strong play and looks for a leak: folding or raising more or less often
  than a strong player would with the same hands. It suits a player close to the baseline with a
  leak.
- `StrengthModel` looks for the hand strengths at which the opponent folds and raises, and how
  often they ignore their cards. It suits a player who follows simple rules of their own, and it
  carries what it learns from one situation to all others.

The last two know nothing about types of player, so they start slower, but no player is too odd for
them. `OpponentModel` uses the one that predicts the opponent best, with a head start for
`TypeModel`. Old evidence fades, so the model can follow a change of style.
"""

import math

import numpy as np

from pokerbot.adapting.beliefs import Beliefs, LearningSettings, shown_chance, softmax
from pokerbot.adapting.leak_model import LeakModel, StrongPlay
from pokerbot.adapting.rates import Prior
from pokerbot.adapting.strength_model import StrengthModel
from pokerbot.adapting.type_model import TypeModel
from pokerbot.game.public import HandRecord
from pokerbot.game.table import STACK

PLENTY = 1e6  # so many decisions that `evidence` holds nothing back
# A habit holds in every pot, or only in pots of up to one of these sizes (in chips, with the bet to
# call).
POTS = (500, 700, 1000, 1400, 2000, 2800, 4000, 5600)
# The starting chance that it holds in every pot, for each model. The sizes share the rest equally.
# Real people of the types keep their habits in big pots (see "Settings" in ADAPTIVE.md). Someone
# who otherwise plays well may play better, or stop pretending, when it gets expensive.
EVERY_POT = {"types": 0.98, "leaks": 0.5, "strength": 0.5}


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

        A read with a leak is compared with the same strong play without it, so that nothing else
        differs.
        """
        return self.strong_play if self.best == "leaks" else self.prior

    @property
    def best(self) -> str:
        """The model that has predicted this opponent best.

        If that is the type model, and it takes them for a strong player, there is nothing to gain
        by it. Then another model that is trusted, because it found a large leak, goes first.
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

        Someone may show a habit only while it is cheap, for example to mislead. So the habit has to
        predict better than strong play in large pots too. It is taken to hold up to some size,
        which is learned, or in every pot. So the trust never grows with the pot.
        """
        every = EVERY_POT[self.best]
        # The log weight of a habit that holds up to each of POTS, and last of one that holds in
        # every pot. Up to its limit it predicts as the model does, and beyond it like strong play.
        limits = np.cumsum(self.by_pot[self.best])
        limits[:-1] += math.log((1 - every) / len(POTS))
        limits[-1] += math.log(every)
        large_enough = slice(np.searchsorted(POTS, pot), None)
        return self.trust * float(softmax(limits)[large_enough].sum())

    def _trust_in(self, name: str) -> float:
        """The type model says so itself, by how unlikely it finds a player close to the baseline.

        The others are trusted once they have predicted this opponent better than the prior. But
        they do that against any strong player whose strategy is not the bot's own, and shifting for
        such a difference only costs. So if the opponent seems strong, the others also have to
        predict them better than strong play without a leak does.
        """
        types = self.models["types"]
        strong = float(types.shares[-1])
        if name == "types":
            return 1 - strong if types.seen else 0.0
        settings = self.settings
        over_prior = _within_one(self.gains[name] / settings.trust_needed)
        over_strong = _within_one((self.over_strong[name] - settings.strong_margin)
                                  / settings.trust_needed)
        return min(over_prior, 1 - strong * (1 - over_strong))

    def chances(self, state, seat, weights):
        return self.models[self.best].chances(state, seat, weights)

    def read(self, history, button, seat, hole, stack=STACK):
        return self.models[self.best].read(history, button, seat, hole, stack)

    def evidence(self, situation: str) -> float:
        """How many decisions of this kind the best model goes by.

        The others start from how people usually act, or from strong play. So nothing speaks for
        holding them back but the doubt that is in `trust`.
        """
        return self.models["strength"].evidence(situation) if self.best == "strength" else PLENTY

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
        """Take in how much better than strong play the model foresaw each of the opponent's
        actions.

        Both go by the hands that the model expected before it, so only this one action counts.
        Someone with a habit in small pots holds other hands in large ones, which the model is right
        about.
        """
        known = self.by_pot[name]
        for state, weights, action, chance in decisions:
            strong = weights @ self.strong_play.chances(state, seat, weights)[:, action]
            known *= math.exp(-1 / self.settings.strong_memory)
            known[np.searchsorted(POTS, state.pot(seat))] += math.log(chance / strong)

    def _judge(self, name: str, gains: np.ndarray) -> None:
        """Take in how much better than the prior a model has predicted a hand. Drop a read that
        fails."""
        self.gains[name] = _add_up(self.gains[name], gains, self.settings.trust_memory)
        if self.gains[name] < -self.settings.surprise:
            # The opponent does not play as learned, or no longer does: mostly start again.
            self.models[name].fade(0.1)
            self.gains[name] = 0.0
            self.by_pot[name] *= 0.1
            if name in self.over_strong:
                self.over_strong[name] = min(0.0, self.over_strong[name])
            self.resets += 1


def _within_one(share: float) -> float:
    return min(1.0, max(0.0, share))


def _add_up(total: float, gains: np.ndarray, memory: float) -> float:
    """`total` with `gains` added, where what is `memory` decisions old counts about a third."""
    for gain in gains:
        total = total * math.exp(-1 / memory) + float(gain)
    return total


def _scores(beliefs: Beliefs, record: HandRecord):
    """The log chance of each of the opponent's actions and of any shown cards."""
    reader = beliefs.read_record(record)
    chances = [seen.chance for seen in reader.decisions]
    if record.shown is not None:
        chances.append(shown_chance(reader.weights, record.shown))
    return np.log(chances), reader.decisions
