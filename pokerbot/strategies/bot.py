"""A player who follows a strategy, and what every player has in common."""

from collections import Counter
from random import Random

from pokerbot.game.table import Action, View
from pokerbot.strategies.strategy import Decision, GtoStrategy


class Bot:
    """A player with `act(view, rng)`. Most have nothing to do when a hand starts."""

    def new_hand(self):
        pass


class GtoBot(Bot):
    """Plays the near-GTO strategy and never changes it."""

    def __init__(self, strategy: GtoStrategy):
        self.strategy = strategy
        # How often each street's decisions came from each `Decision.source`.
        self.sources = Counter()

    def decide(self, view: View) -> Decision:
        return self.strategy.decide(view)

    def act(self, view: View, rng: Random) -> Action:
        decision = self.decide(view)
        self.sources[view.street, decision.source] += 1
        return decision.pick(rng)
