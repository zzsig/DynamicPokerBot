"""Scripted opponents with one clear habit each, used to test the bot."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from random import Random

from pokerbot.cards import DECK, RANKS, hand_value
from pokerbot.strategy import Decision, GtoStrategy
from pokerbot.table import CHECK, FOLD, Action, View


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


def sized_bet(view: View, size: float) -> Action:
    """A bet or raise of `size` times the pot after calling."""
    return view.raise_to(max(view.street_bets) + round(size * (view.pot + view.to_call)))


@dataclass
class StyleBot(Bot):
    """Plays by hand strength alone, with fixed limits for calling, raising and bluffing."""

    call_above: float  # strength needed to call a small bet; bigger bets need more
    raise_above: float
    bluff: float  # chance of raising with any hand
    size: float  # raise size as a share of the pot

    def act(self, view: View, rng: Random) -> Action:
        mine = strength(view.hole, view.board)
        price = view.to_call / (view.pot + view.to_call)
        if view.can_raise and (mine >= self.raise_above or rng.random() < self.bluff):
            return sized_bet(view, self.size)
        if not view.to_call:
            return CHECK
        return view.passive if mine >= self.call_above + 0.4 * price else FOLD


class RandomBot(Bot):
    """Picks fold, call or a random legal raise."""

    def act(self, view: View, rng: Random) -> Action:
        options = [view.passive] + ([FOLD] if view.to_call else [])
        if view.can_raise:
            options.append(Action("raise", rng.randint(view.min_raise_to, view.max_raise_to)))
        return rng.choice(options)


class AllInBot(Bot):
    """Goes all in at every chance."""

    def act(self, view: View, rng: Random) -> Action:
        return view.raise_to(view.max_raise_to) if view.can_raise else view.passive


@dataclass
class BettingBot(Bot):
    """Bets often with any hand, and mostly gives up when the other player raises or bets."""

    bet: float = 0.7  # chance of betting when it is free to check
    size: float = 0.67
    continue_above: float = 0.8

    def act(self, view: View, rng: Random) -> Action:
        opening = not view.to_call or (view.street == "preflop" and max(view.street_bets) == 100)
        if opening and view.can_raise and rng.random() < self.bet:
            return sized_bet(view, self.size)
        if opening or strength(view.hole, view.board) >= self.continue_above:
            return view.passive
        return FOLD


OPPONENTS = {
    "always-all-in": AllInBot,
    "random": RandomBot,
    "always-calls": lambda: StyleBot(call_above=-1, raise_above=2, bluff=0, size=0),
    "calls-too-much": lambda: StyleBot(call_above=0.25, raise_above=0.92, bluff=0.01, size=0.5),
    "folds-too-much": lambda: StyleBot(call_above=0.7, raise_above=0.9, bluff=0.02, size=0.75),
    "tight-aggressive": lambda: StyleBot(call_above=0.5, raise_above=0.8, bluff=0.06, size=0.75),
    # Added after the rules in `strategy` were chosen, to test them on opponents they never saw.
    "bets-often": BettingBot,
    "traps": lambda: StyleBot(call_above=0.4, raise_above=0.97, bluff=0, size=1.0),
    "bets-big": lambda: StyleBot(call_above=0.5, raise_above=0.85, bluff=0.12, size=1.5),
    "bets-small": lambda: StyleBot(call_above=0.4, raise_above=0.6, bluff=0.1, size=0.3),
    "solid": lambda: StyleBot(call_above=0.4, raise_above=0.7, bluff=0.1, size=0.6),
    "maniac": lambda: StyleBot(call_above=0.3, raise_above=0.55, bluff=0.35, size=1.0),
}
