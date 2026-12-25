"""More opponents for testing the adapting bot.

The leaky ones play the baseline strategy with one planted fault, so any gain against them comes
from reading the fault and not from a weakness of the baseline against an odd style. The others
change style during a session, to test that the bot notices.
"""

from random import Random

from pokerbot.boards import board_table, combo_index
from pokerbot.opponents import OPPONENTS, BettingBot, GtoBot, StyleBot
from pokerbot.strategy import Decision
from pokerbot.table import Action, View


class LeakyBot(GtoBot):
    """The baseline, but `share` of the chance of one kind of action goes to another kind."""

    def __init__(self, strategy, source: str, target: str, share: float, streets=None):
        super().__init__(strategy)
        self.source, self.target, self.share, self.streets = source, target, share, streets

    def decide(self, view: View) -> Decision:
        return self.leak(view, self.strategy.decide(view))

    def leak(self, view: View, decision: Decision) -> Decision:
        if self.streets and view.street not in self.streets:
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

    def act(self, view: View, rng: Random) -> Action:
        return self.decide(view).pick(rng)


class PickyLeakyBot(LeakyBot):
    """A leak only with hands that beat between `low` and `high` of the possible hands."""

    def __init__(self, strategy, source, target, share, streets=None, low=0.0, high=1.0):
        super().__init__(strategy, source, target, share, streets)
        self.low, self.high = low, high

    def picks(self, hole, board) -> bool:
        return self.low <= board_table(board).strength[combo_index(hole)] < self.high

    def decide(self, view: View) -> Decision:
        if not self.picks(view.hole, view.board):
            return self.strategy.decide(view)
        return super().decide(view)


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


# Each entry makes a new opponent from (strategy, hands in the session).
TUNING = {
    "leaky-folds": lambda s, n: LeakyBot(s, "passive", "fold", 0.5),
    "leaky-passive": lambda s, n: LeakyBot(s, "raise", "passive", 0.6),
    "folds-too-much": lambda s, n: OPPONENTS["folds-too-much"](),
    "calls-too-much": lambda s, n: OPPONENTS["calls-too-much"](),
    "maniac": lambda s, n: OPPONENTS["maniac"](),
    "itself": lambda s, n: GtoBot(s),
}
HELD_OUT = {
    "leaky-calls": lambda s, n: LeakyBot(s, "fold", "passive", 0.6),
    "leaky-gives-up": lambda s, n: LeakyBot(s, "passive", "fold", 0.7, ("turn", "river")),
    "leaky-aggressive": lambda s, n: LeakyBot(s, "passive", "raise", 0.4),
    "tight-aggressive": lambda s, n: OPPONENTS["tight-aggressive"](),
    "always-calls": lambda s, n: OPPONENTS["always-calls"](),
    "very-tight": lambda s, n: StyleBot(call_above=0.8, raise_above=0.95, bluff=0, size=0.6),
    "random": lambda s, n: OPPONENTS["random"](),
    "traps": lambda s, n: OPPONENTS["traps"](),
    "bets-often": lambda s, n: OPPONENTS["bets-often"](),
    "solid": lambda s, n: OPPONENTS["solid"](),
    "switches-to-maniac": lambda s, n: SwitchingBot(
        OPPONENTS["folds-too-much"](), OPPONENTS["maniac"](), n // 2),
    # Bait: fold far too much, then stop folding once the bot has learned to bluff freely.
    "baits-then-calls": lambda s, n: SwitchingBot(
        LeakyBot(s, "passive", "fold", 0.7), LeakyBot(s, "fold", "passive", 0.6), n // 2),
}
# Added after a fault found on HELD_OUT was fixed, so the fix can be tested on opponents that the
# bot has never met. The leaks differ in kind, size and street.
CONFIRM = {
    "leaky-raises-calls": lambda s, n: LeakyBot(s, "passive", "raise", 0.25),
    "leaky-raises-folds": lambda s, n: LeakyBot(s, "fold", "raise", 0.3),
    "leaky-raises-late": lambda s, n: LeakyBot(s, "passive", "raise", 0.5, ("turn", "river")),
    "leaky-calls-a-little": lambda s, n: LeakyBot(s, "fold", "passive", 0.3),
    "leaky-folds-a-little": lambda s, n: LeakyBot(s, "passive", "fold", 0.25),
    "leaky-slows-down": lambda s, n: LeakyBot(s, "raise", "passive", 0.5,
                                              ("flop", "turn", "river")),
    "leaky-switches": lambda s, n: SwitchingBot(
        LeakyBot(s, "fold", "passive", 0.5), LeakyBot(s, "passive", "raise", 0.35), n // 2),
    "bets-big": lambda s, n: OPPONENTS["bets-big"](),
    "bets-small": lambda s, n: OPPONENTS["bets-small"](),
    "gambler": lambda s, n: StyleBot(call_above=0.2, raise_above=0.8, bluff=0.15, size=1.2),
    "careful": lambda s, n: StyleBot(call_above=0.55, raise_above=0.95, bluff=0.03, size=0.5),
}
# Added to test whether the button may open more hands. Some fold too much before the flop, which
# more openings should win from, and some raise back or never give up, which should punish them.
OPENINGS = {
    "leaky-folds-first": lambda s, n: LeakyBot(s, "passive", "fold", 0.5, ("preflop",)),
    "leaky-reraises-first": lambda s, n: LeakyBot(s, "passive", "raise", 0.4, ("preflop",)),
    "leaky-calls-first": lambda s, n: LeakyBot(s, "fold", "passive", 0.5, ("preflop",)),
    "leaky-folds-flop": lambda s, n: LeakyBot(s, "passive", "fold", 0.5, ("flop",)),
    "leaky-raises-flop": lambda s, n: LeakyBot(s, "passive", "raise", 0.3, ("flop",)),
    "leaky-calls-late": lambda s, n: LeakyBot(s, "fold", "passive", 0.5, ("turn", "river")),
    "nit": lambda s, n: StyleBot(call_above=0.75, raise_above=0.92, bluff=0.01, size=0.8),
    "sticky": lambda s, n: StyleBot(call_above=0.3, raise_above=0.85, bluff=0.05, size=0.7),
    "reraiser": lambda s, n: StyleBot(call_above=0.45, raise_above=0.65, bluff=0.2, size=0.9),
    "half-bluffer": lambda s, n: BettingBot(bet=0.5, size=1.0, continue_above=0.7),
}
# Added to test solving against the opponent's habits (see EXPLOITING.md). In the last four the leak
# depends on the hand, as it would with a person, which is not how the bot pictures a leak.
SOLVED = {
    "leaky-folds-third": lambda s, n: LeakyBot(s, "passive", "fold", 0.35),
    "leaky-calls-after": lambda s, n: LeakyBot(s, "fold", "passive", 0.45,
                                               ("flop", "turn", "river")),
    "leaky-raises-middle": lambda s, n: LeakyBot(s, "passive", "raise", 0.3, ("flop", "turn")),
    "leaky-timid-turn": lambda s, n: LeakyBot(s, "raise", "passive", 0.8, ("turn",)),
    "leaky-folds-weak": lambda s, n: PickyLeakyBot(s, "passive", "fold", 1.0, high=0.5),
    "leaky-calls-fair": lambda s, n: PickyLeakyBot(s, "fold", "passive", 0.8, low=0.35),
    "leaky-bluffs-weak": lambda s, n: PickyLeakyBot(s, "passive", "raise", 0.4,
                                                    ("turn", "river"), high=0.4),
    "leaky-value-only": lambda s, n: PickyLeakyBot(s, "raise", "passive", 1.0,
                                                   ("turn", "river"), high=0.75),
}
# Kept unplayed until the settings have been tuned on the strongest strategy (run F in ADAPTIVE.md).
RETUNED = {
    "leaky-calls-flop": lambda s, n: LeakyBot(s, "fold", "passive", 0.45, ("flop",)),
    "leaky-folds-river": lambda s, n: LeakyBot(s, "passive", "fold", 0.6, ("river",)),
    "leaky-raises-river": lambda s, n: LeakyBot(s, "passive", "raise", 0.35, ("river",)),
    "leaky-passive-late": lambda s, n: LeakyBot(s, "raise", "passive", 0.7, ("turn", "river")),
    "leaky-bluffs-early": lambda s, n: LeakyBot(s, "fold", "raise", 0.2, ("preflop", "flop")),
    "leaky-tightens-up": lambda s, n: SwitchingBot(
        LeakyBot(s, "fold", "passive", 0.4), LeakyBot(s, "passive", "fold", 0.4), n // 2),
    "loose-passive": lambda s, n: StyleBot(call_above=0.25, raise_above=0.97, bluff=0, size=0.5),
    "loose-aggressive": lambda s, n: StyleBot(call_above=0.4, raise_above=0.7, bluff=0.25,
                                              size=0.75),
    "overbettor": lambda s, n: StyleBot(call_above=0.5, raise_above=0.88, bluff=0.08, size=2.0),
    "steady-bettor": lambda s, n: BettingBot(bet=0.35, size=0.6, continue_above=0.55),
}
PRACTICE = TUNING | HELD_OUT | CONFIRM | OPENINGS | SOLVED | RETUNED
# The fairest test: these play the baseline itself with one fault.
NEAR_BASELINE = [name for name in PRACTICE if name.startswith("leaky-")]
# Beating these says little, because almost any change to the baseline wins more from them.
EASIEST = ("random", "always-calls")
