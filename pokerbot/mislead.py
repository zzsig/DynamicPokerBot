"""Measure what an attacker gains by misleading the adapting bot on purpose.

The misleader first plays for a while with a big, false habit, so that the bot learns to exploit it. Then it
becomes the attacker of `pokerbot.attack`, which knows exactly how the bot plays by now, what it
has learned included. The bot keeps learning all the while. The same attack on the baseline, with
the same cards, shows what adapting itself costs.
"""

from dataclasses import dataclass, replace

import numpy as np

from pokerbot.adaptive import AdaptiveBot
from pokerbot.attack import Attacker
from pokerbot.calibrate import adapt_settings, stored
from pokerbot.opponents import GtoBot
from pokerbot.practice import LeakyBot, SwitchingBot
from pokerbot.sessions import play_session, summary
from pokerbot.strategy import Decision

# The false habits. "none" attacks from the first hand.
HABITS = {
    "none": None,
    "folds": ("passive", "fold", 0.7),
    "calls": ("fold", "passive", 0.7),
    "raises": ("passive", "raise", 0.5),
}
# The attacker's idea of the bot leaves this much room for being slightly wrong.
DOUBT = 0.001


class KnownBot:
    """The adapting bot as a strategy that an attacker can read.

    The bot's choice depends a little on its exact cards. Working that out for every hand would be
    far too slow, so hands that the baseline plays alike are read as the first of them. That can
    only make the attacker weaker, because the hands themselves are played and scored for real.
    """

    def __init__(self, bot: AdaptiveBot):
        self.bot = bot
        self._examples = {}

    def spot(self, view):
        return self.bot.strategy.spot(view)

    def card_group(self, hole, board):
        group = self.bot.strategy.card_group(hole, board)
        self._examples.setdefault((board, group), hole)
        return group

    def decide_for(self, spot, group) -> Decision:
        view = replace(spot.view, hole=self._examples[spot.view.board, group])
        decision = self.bot.adjust(view, self.bot.strategy.decide_for(spot, group))
        even = DOUBT / len(decision.actions)
        return replace(decision, probabilities=tuple(
            (1 - DOUBT) * p + even for p in decision.probabilities))


@dataclass
class Attack:
    """One kind of attack, repeated over independent sessions."""

    strategy: object
    prior: object
    habit: str
    deals: int = 300  # in each session
    misleading: int = 75  # how many of those come first, to show the false habit
    first_street: str = "preflop"
    unknown_sizes: bool = False
    seed: int = 1

    def __post_init__(self):
        if not HABITS[self.habit]:
            self.misleading = 0

    def session(self, adapting: bool, index: int) -> np.ndarray:
        """The attacker's winnings in chips for each deal, averaged over both sides of it."""
        bots = []

        def make_bot():
            bots.append(AdaptiveBot.fresh(self.strategy, self.prior, adapt_settings(self.strategy))
                        if adapting
                        else GtoBot(self.strategy))
            return bots[-1]

        def make_attacker():
            known = KnownBot(bots[-1]) if adapting else self.strategy
            attacker = Attacker(known, self.first_street, self.unknown_sizes)
            if not self.misleading:
                return attacker
            return SwitchingBot(LeakyBot(stored(self.strategy), *HABITS[self.habit]), attacker,
                                self.misleading)

        return -play_session(make_bot, make_attacker, self.deals, self.seed, index)

    def describe(self, baseline: np.ndarray, adapting: np.ndarray) -> str:
        """The attacker's results, from one row per session and one column per deal."""
        cut = self.misleading
        parts = {"whole session": slice(None)}
        if cut:
            parts |= {"while misleading": slice(cut), "while attacking": slice(cut, None)}
        lines = [f"false habit: {self.habit}"]
        for title, part in parts.items():
            old, new = baseline[:, part], adapting[:, part]
            lines += [f"  {title}", f"    wins from baseline  {summary(old)}",
                      f"    wins from adapting  {summary(new)}",
                      f"    cost of adapting    {summary(new - old)}"]
        return "\n".join(lines)
