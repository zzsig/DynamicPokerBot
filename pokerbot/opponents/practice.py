"""More opponents for testing the adapting bot.

The leaky ones play the baseline strategy with one planted fault, so any gain against them comes
from reading the fault and not from a weakness of the baseline against an odd style. The others
have rules of their own, or change style during a session, to test that the bot notices.
"""

from random import Random

from pokerbot.game.boards import board_table, combo_index
from pokerbot.game.table import STREETS, Action, View
from pokerbot.opponents.scripted import OPPONENTS, BettingBot, StyleBot
from pokerbot.strategies.bot import GtoBot
from pokerbot.strategies.strategy import Decision


class LeakyBot(GtoBot):
    """The baseline, but `share` of the chance of one kind of action goes to another kind.

    The leak may be limited to some streets, and to `hands` that beat a share of the possible hands
    between two limits.
    """

    def __init__(self, strategy, source: str, target: str, share: float, streets=STREETS,
                 hands=None):
        super().__init__(strategy)
        self.source, self.target, self.share = source, target, share
        self.streets, self.hands = streets, hands

    def decide(self, view: View) -> Decision:
        decision = super().decide(view)
        if view.street not in self.streets:
            return decision
        if self.hands:
            beats = board_table(view.board).strength[combo_index(view.hole)]
            if not self.hands[0] <= beats < self.hands[1]:
                return decision
        row = list(decision.probabilities)
        kinds = ["passive" if a.kind in ("check", "call") else a.kind for a in decision.actions]
        # A free check is not a call, so a player who folds too much still never folds for free.
        if self.target not in kinds or (self.target == "fold" and not view.to_call):
            return decision
        taken = 0.0
        for i, kind in enumerate(kinds):
            if kind == self.source:
                taken += self.share * row[i]
                row[i] *= 1 - self.share
        row[kinds.index(self.target)] += taken
        return Decision(decision.actions, tuple(row), decision.source)


class SwitchingBot:
    """Plays one style for `after` hands and then another for the rest of the session."""

    def __init__(self, first, second, after: int):
        self.first, self.second, self.after = first, second, after
        self.hands = 0

    @property
    def current(self):
        return self.first if self.hands <= self.after else self.second

    def new_hand(self):
        self.hands += 1
        self.current.new_hand()

    def act(self, view: View, rng: Random) -> Action:
        return self.current.act(view, rng)


# These give functions that make a new opponent from (strategy, hands in the session).


def leaky(*leak, **options):
    return lambda strategy, hands: LeakyBot(strategy, *leak, **options)


def scripted(make, **options):
    return lambda strategy, hands: make(**options)


def switching(first, second):
    return lambda strategy, hands: SwitchingBot(first(strategy, hands), second(strategy, hands),
                                                hands // 2)


# The bot was tuned on the first set. Each later one was written for one new test.
TUNING = {
    "leaky-folds": leaky("passive", "fold", 0.5),
    "leaky-passive": leaky("raise", "passive", 0.6),
    "folds-too-much": scripted(OPPONENTS["folds-too-much"]),
    "calls-too-much": scripted(OPPONENTS["calls-too-much"]),
    "maniac": scripted(OPPONENTS["maniac"]),
    "itself": lambda strategy, hands: GtoBot(strategy),
}
HELD_OUT = {
    "leaky-calls": leaky("fold", "passive", 0.6),
    "leaky-gives-up": leaky("passive", "fold", 0.7, ("turn", "river")),
    "leaky-aggressive": leaky("passive", "raise", 0.4),
    "tight-aggressive": scripted(OPPONENTS["tight-aggressive"]),
    "always-calls": scripted(OPPONENTS["always-calls"]),
    "very-tight": scripted(StyleBot, call_above=0.8, raise_above=0.95, bluff=0, size=0.6),
    "random": scripted(OPPONENTS["random"]),
    "traps": scripted(OPPONENTS["traps"]),
    "bets-often": scripted(OPPONENTS["bets-often"]),
    "solid": scripted(OPPONENTS["solid"]),
    "switches-to-maniac": switching(scripted(OPPONENTS["folds-too-much"]),
                                    scripted(OPPONENTS["maniac"])),
    # Bait: fold far too much, then stop folding once the bot has learned to bluff freely.
    "baits-then-calls": switching(leaky("passive", "fold", 0.7), leaky("fold", "passive", 0.6)),
}
CONFIRM = {
    "leaky-raises-calls": leaky("passive", "raise", 0.25),
    "leaky-raises-folds": leaky("fold", "raise", 0.3),
    "leaky-raises-late": leaky("passive", "raise", 0.5, ("turn", "river")),
    "leaky-calls-a-little": leaky("fold", "passive", 0.3),
    "leaky-folds-a-little": leaky("passive", "fold", 0.25),
    "leaky-slows-down": leaky("raise", "passive", 0.5, ("flop", "turn", "river")),
    "leaky-switches": switching(leaky("fold", "passive", 0.5), leaky("passive", "raise", 0.35)),
    "bets-big": scripted(OPPONENTS["bets-big"]),
    "bets-small": scripted(OPPONENTS["bets-small"]),
    "gambler": scripted(StyleBot, call_above=0.2, raise_above=0.8, bluff=0.15, size=1.2),
    "careful": scripted(StyleBot, call_above=0.55, raise_above=0.95, bluff=0.03, size=0.5),
}
# For letting the button open more hands: some fold too much before the flop, others fight back.
OPENINGS = {
    "leaky-folds-first": leaky("passive", "fold", 0.5, ("preflop",)),
    "leaky-reraises-first": leaky("passive", "raise", 0.4, ("preflop",)),
    "leaky-calls-first": leaky("fold", "passive", 0.5, ("preflop",)),
    "leaky-folds-flop": leaky("passive", "fold", 0.5, ("flop",)),
    "leaky-raises-flop": leaky("passive", "raise", 0.3, ("flop",)),
    "leaky-calls-late": leaky("fold", "passive", 0.5, ("turn", "river")),
    "nit": scripted(StyleBot, call_above=0.75, raise_above=0.92, bluff=0.01, size=0.8),
    "sticky": scripted(StyleBot, call_above=0.3, raise_above=0.85, bluff=0.05, size=0.7),
    "reraiser": scripted(StyleBot, call_above=0.45, raise_above=0.65, bluff=0.2, size=0.9),
    "half-bluffer": scripted(BettingBot, bet=0.5, size=1.0, continue_above=0.7),
}
# For solving against habits (EXPLOITING.md). In the last four the leak depends on the hand, as it
# would with a person, which is not how the bot pictures a leak.
SOLVED = {
    "leaky-folds-third": leaky("passive", "fold", 0.35),
    "leaky-calls-after": leaky("fold", "passive", 0.45, ("flop", "turn", "river")),
    "leaky-raises-middle": leaky("passive", "raise", 0.3, ("flop", "turn")),
    "leaky-timid-turn": leaky("raise", "passive", 0.8, ("turn",)),
    "leaky-folds-weak": leaky("passive", "fold", 1.0, hands=(0.0, 0.5)),
    "leaky-calls-fair": leaky("fold", "passive", 0.8, hands=(0.35, 1.0)),
    "leaky-bluffs-weak": leaky("passive", "raise", 0.4, ("turn", "river"), hands=(0.0, 0.4)),
    "leaky-value-only": leaky("raise", "passive", 1.0, ("turn", "river"), hands=(0.0, 0.75)),
}
# For the bolder settings (run F in ADAPTIVE.md).
RETUNED = {
    "leaky-calls-flop": leaky("fold", "passive", 0.45, ("flop",)),
    "leaky-folds-river": leaky("passive", "fold", 0.6, ("river",)),
    "leaky-raises-river": leaky("passive", "raise", 0.35, ("river",)),
    "leaky-passive-late": leaky("raise", "passive", 0.7, ("turn", "river")),
    "leaky-bluffs-early": leaky("fold", "raise", 0.2, ("preflop", "flop")),
    "leaky-tightens-up": switching(leaky("fold", "passive", 0.4), leaky("passive", "fold", 0.4)),
    "loose-passive": scripted(StyleBot, call_above=0.25, raise_above=0.97, bluff=0, size=0.5),
    "loose-aggressive": scripted(StyleBot, call_above=0.4, raise_above=0.7, bluff=0.25, size=0.75),
    "overbettor": scripted(StyleBot, call_above=0.5, raise_above=0.88, bluff=0.08, size=2.0),
    "steady-bettor": scripted(BettingBot, bet=0.35, size=0.6, continue_above=0.55),
}
PRACTICE = TUNING | HELD_OUT | CONFIRM | OPENINGS | SOLVED | RETUNED
# The fairest test: these play the baseline itself with one fault.
NEAR_BASELINE = [name for name in PRACTICE if name.startswith("leaky-")]
# Beating these says little, because almost any change to the baseline wins more from them.
EASIEST = ("random", "always-calls")
