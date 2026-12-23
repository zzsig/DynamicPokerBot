"""Scripted opponents with one clear habit each, used to test the bot.

A bot is any object with `new_hand()` and `act(view, rng)`.
"""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from random import Random

from pokerbot.cards import DECK, RANKS, hand_value
from pokerbot.strategy import GtoStrategy
from pokerbot.table import CHECK, FOLD, Action, View


class GtoBot:
    """Plays the near-GTO strategy and never changes it."""

    def __init__(self, strategy: GtoStrategy):
        self.strategy = strategy
        # How often each street's decisions came from each `Decision.source`.
        self.sources = Counter()

    def new_hand(self):
        pass

    def act(self, view: View, rng: Random) -> Action:
        decision = self.strategy.decide(view)
        self.sources[view.street, decision.source] += 1
        return decision.pick(rng)


@lru_cache(maxsize=1 << 16)
def strength(hole: tuple[str, ...], board: tuple[str, ...]) -> float:
    """Roughly the share of random hands this one is ahead of right now, from 0 to 1."""
    if not board:
        high, low = sorted((RANKS.index(card[0]) for card in hole), reverse=True)
        if high == low:
            return 0.6 + high / 30
        suited = hole[0][1] == hole[1][1]
        return min(0.95, (high + low) / 28 + 0.06 * suited + 0.04 * (high - low <= 2))
    mine = hand_value(hole + board)
    rest = [card for card in DECK if card not in hole + board]
    wins = total = 0.0
    for pair in combinations(rest, 2):
        theirs = hand_value(pair + board)
        wins += 1.0 if mine > theirs else 0.5 if mine == theirs else 0.0
        total += 1
    return wins / total


@dataclass
class StyleBot:
    """Plays by hand strength alone, with fixed limits for calling, raising and bluffing."""

    call_above: float  # strength needed to call a small bet; bigger bets need more
    raise_above: float
    bluff: float  # chance of raising with any hand
    size: float  # raise size as a share of the pot

    def new_hand(self):
        pass

    def act(self, view: View, rng: Random) -> Action:
        mine = strength(view.hole, view.board)
        price = view.to_call / (view.pot + view.to_call)
        if view.can_raise and (mine >= self.raise_above or rng.random() < self.bluff):
            pot_after_call = view.pot + view.to_call
            return view.raise_to(max(view.street_bets) + round(self.size * pot_after_call))
        if not view.to_call:
            return CHECK
        return view.passive if mine >= self.call_above + 0.4 * price else FOLD


class RandomBot:
    """Picks fold, call or a random legal raise."""

    def new_hand(self):
        pass

    def act(self, view: View, rng: Random) -> Action:
        options = [view.passive] + ([FOLD] if view.to_call else [])
        if view.can_raise:
            options.append(Action("raise", rng.randint(view.min_raise_to, view.max_raise_to)))
        return rng.choice(options)


class AllInBot:
    """Goes all in at every chance."""

    def new_hand(self):
        pass

    def act(self, view: View, rng: Random) -> Action:
        return view.raise_to(view.max_raise_to) if view.can_raise else view.passive


OPPONENTS = {
    "always-all-in": AllInBot,
    "random": RandomBot,
    "always-calls": lambda: StyleBot(call_above=-1, raise_above=2, bluff=0, size=0),
    "calls-too-much": lambda: StyleBot(call_above=0.25, raise_above=0.92, bluff=0.01, size=0.5),
    "folds-too-much": lambda: StyleBot(call_above=0.7, raise_above=0.9, bluff=0.02, size=0.75),
    "tight-aggressive": lambda: StyleBot(call_above=0.5, raise_above=0.8, bluff=0.06, size=0.75),
    "maniac": lambda: StyleBot(call_above=0.3, raise_above=0.55, bluff=0.35, size=1.0),
}
