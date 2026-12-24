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
    "final-1": Kind(replace(AVERAGE, raises_with=0.62, bets_with=0.52, calls_with=0.36,
                            fears_reraise=0.03, fears_size=0.03, traps=0.03, bet_size=0.8,
                            barrels=0.1, continues=0.35)),
    # Bets big with good hands and small with poor ones.
    "final-2": Kind(replace(AVERAGE, tell=0.8, bets_with=0.45, stabs=0.35, continues=0.7,
                            barrels=0.35, bet_size=0.55, calls_with=0.35)),
    # Loose and curious: calls to the end to see the other hand, less so before the flop.
    "final-3": Kind(replace(AVERAGE, opens=0.45, limps=0.3, defends=0.5, calls_with=0.24,
                            fears_later=-0.02, fears_size=0.02, stabs=0.2, bet_size=0.5)),
    # Quiet until the river, then bluffs with everything that missed.
    "final-4": Kind(replace(AVERAGE, stabs=0.12, barrels=0.15, river_bluffs=4.5, chases=0.45,
                            continues=0.35, bet_size=0.75, bets_with=0.62)),
    # Opens nearly everything, and folds to nearly any raise.
    "final-5": Kind(replace(AVERAGE, opens=0.85, limps=0.1, defends=0.45, stands=0.1,
                            all_in_with=0.03, reraises=0.08, continues=0.65, barrels=0.35,
                            stabs=0.3, fears_reraise=0.3, calls_with=0.37)),
    # Never raises before the flop, then bets at every pot.
    "final-6": Kind(replace(AVERAGE, opens=0.03, limps=0.93, raises_limps=0.03, reraises=0.01,
                            defends=0.75, stabs=0.6, barrels=0.5, continues=0.7, bets_with=0.42,
                            bluff_raises=0.08, bet_size=0.7)),
    # Folds too much and only bets small, whatever it has.
    "final-7": Kind(replace(AVERAGE, opens=0.3, limps=0.3, defends=0.4, open_size=2.0,
                            calls_with=0.4, fears_later=0.06, bet_size=0.25, raise_times=2.0,
                            bets_with=0.4, stabs=0.45, continues=0.75, barrels=0.45, traps=0.05)),
    # Careful, but now and then loses patience and plays wildly for a while.
    "final-8": MoodyKind(
        replace(AVERAGE, opens=0.35, limps=0.25, defends=0.42, calls_with=0.36, stabs=0.1),
        other=replace(AVERAGE, opens=0.75, limps=0.5, defends=0.85, reraises=0.2, stands=0.55,
                      calls_with=0.2, raises_with=0.65, bets_with=0.42, stabs=0.45, barrels=0.5,
                      continues=0.8, bluff_raises=0.12, bet_size=0.9)),
}
