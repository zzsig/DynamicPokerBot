"""STOP: do not read this file if you work on how the bot plays or adapts.

These weak players are kept for final tests with `python -m pokerbot.score --set final`. A test on
them only means something while nobody has tuned the bot to them, so they have no telling names, and
notes, pull requests and messages must not say how they play. Tune on `weak.PRACTICE` instead.
"""

from dataclasses import dataclass, field, replace
from random import Random

from pokerbot.weak import AVERAGE, Habits, Kind, Person


class Moody(Person):
    """Plays by its habits, except for a stretch of hands now and then when it plays by others."""

    def __init__(self, habits: Habits, other: Habits, every: int, lasts: int, first: int):
        super().__init__(habits)
        self.moods = habits, other
        self.every, self.lasts, self.first = every, lasts, first
        self.hands = 0

    def new_hand(self):
        place = (self.hands - self.first) % self.every
        self.habits = self.moods[self.hands >= self.first and place < self.lasts]
        self.hands += 1


@dataclass(frozen=True, slots=True)
class MoodyKind(Kind):
    other: Habits = field(default=AVERAGE)

    def meet(self, name):
        rng = Random(f"person-{name}")
        return Moody(self.habits.vary(rng, self.variation), self.other.vary(rng, self.variation),
                     every=rng.randint(40, 80), lasts=rng.randint(12, 25),
                     first=rng.randint(10, 60))


FINAL = {
    # Goes all the way with one good pair.
    "final-1": Kind(replace(AVERAGE, raises_with=0.6, bets_with=0.52, calls_with=0.3,
                            fears_reraise=0.02, fears_size=0.05, traps=0.03, bet_size=0.8)),
    # Bets big with good hands and small with poor ones.
    "final-2": Kind(replace(AVERAGE, tell=2.0, acts_like=0.2, bets_with=0.48, stabs=0.25,
                            continues=0.65, barrels=0.5)),
    # Loose and curious: calls to the end to see the other hand, less so before the flop.
    "final-3": Kind(replace(AVERAGE, opens=0.5, limps=0.5, defends=0.6, calls_with=0.19,
                            raises_with=0.62, bets_with=0.51, fears_size=0.1, fears_later=0.0,
                            fears_reraise=0.2, continues=0.42, stabs=0.1, bluff_raises=0.12)),
    # Quiet until the river, then bluffs with most of what missed.
    "final-4": Kind(replace(AVERAGE, stabs=0.08, barrels=0.14, river_bluffs=5.0, chases=0.4,
                            continues=0.35, bets_with=0.62)),
    # Opens nearly everything, and folds to most raises.
    "final-5": Kind(replace(AVERAGE, opens=0.86, limps=0.13, defends=0.47, stands=0.26,
                            all_in_with=0.06, calls_with=0.3, raises_with=0.79, bets_with=0.63,
                            fears_size=0.15, continues=0.56, stabs=0.12, river_bluffs=0.9,
                            bluff_raises=0.21, tell=0.7, acts_like=0.8)),
    # Seldom raises before the flop, then bets at most pots.
    "final-6": Kind(replace(AVERAGE, opens=0.05, limps=0.86, raises_limps=0.2, reraises=0.1,
                            defends=0.72, calls_with=0.22, raises_with=0.7, bets_with=0.39,
                            fears_size=0.08, fears_later=0.07, continues=0.44, barrels=0.56,
                            stabs=0.3, river_bluffs=0.8, bluff_raises=0.09, tell=0.8)),
    # Gives up more on every street, and only bets small, whatever it has.
    "final-7": Kind(replace(AVERAGE, opens=0.45, limps=0.35, raises_limps=0.34, defends=0.56,
                            open_size=2.2, calls_with=0.28, raises_with=0.7, bets_with=0.51,
                            fears_later=0.12, fears_reraise=0.03, barrels=0.55, stabs=0.19,
                            river_bluffs=1.0, bluff_raises=0.09, bet_size=0.36, raise_times=2.4,
                            tell=0.3)),
    # Careful, but now and then loses patience and plays wildly for a while.
    "final-8": MoodyKind(
        replace(AVERAGE, opens=0.49, limps=0.07, raises_limps=0.2, defends=0.42, reraises=0.13,
                stands=0.29, calls_with=0.3, fears_size=0.16, barrels=0.32, stabs=0.04),
        other=replace(AVERAGE, opens=0.85, limps=0.5, raises_limps=0.5, defends=0.85,
                      reraises=0.35, stands=0.6, all_in_with=0.12, calls_with=0.18,
                      raises_with=0.65, bets_with=0.48, continues=0.85, barrels=0.7, stabs=0.45,
                      bluff_raises=0.25, bet_size=0.85)),
}
