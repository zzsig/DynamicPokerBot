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


# Each is a random one of the counted people in WEAK-PLAYERS.md, and nobody chose them for it. The
# last is two of them, because people have moods. They have these numbers in the column "person" of
# counts.csv.gz: 2607, 2664, 1443, 980, 1136, 823, 2941, 180 and 2297, which are
# numpy.random.default_rng(20260).choice(3228, 9, replace=False).
#
# How often each does something was drawn from what is likely, given their hands and how much people
# differ in general, so a few lucky hands do not become a habit: 200 people drawn like this differ
# from the average by 1.01 times as much as real ones do. The habits were then fitted to that.
LIKENESS = 0.4  # the people met differ less than those of a practice kind: each is like one person
FINAL = {
    "final-9": Kind(replace(
        AVERAGE, opens=0.52, limps=0.018, raises_limps=0.21, defends=0.3, reraises=0.17, stands=0.1,
        all_in_with=0.048, open_size=2.98, calls_with=0.29, raises_with=0.76, bets_with=0.65,
        fears_later=0.0, fears_reraise=0.43, continues=0.52, barrels=0.38, stabs=0.003,
        river_bluffs=1.48, bluff_raises=0.22, bet_size=0.57, tell=0.88, acts_like=0.66), LIKENESS),
    "final-10": Kind(replace(
        AVERAGE, opens=0.28, limps=0.56, raises_limps=0.15, defends=0.66, reraises=0.065,
        stands=0.26, all_in_with=0.013, open_size=2.76, calls_with=0.2, raises_with=0.65,
        bets_with=0.71, fears_size=0.2, fears_later=0.03, fears_reraise=0.064, continues=0.75,
        barrels=0.65, stabs=0.43, river_bluffs=0.44, bluff_raises=0.017, bet_size=0.59, tell=0.77,
        acts_like=0.68), LIKENESS),
    "final-11": Kind(replace(
        AVERAGE, opens=0.45, limps=0.097, raises_limps=0.31, defends=0.54, reraises=0.21,
        stands=0.24, all_in_with=0.032, open_size=2.93, calls_with=0.17, raises_with=0.91,
        bets_with=0.53, fears_size=0.18, fears_later=0.13, fears_reraise=0.34, continues=0.53,
        barrels=0.74, stabs=0.12, river_bluffs=0.69, bluff_raises=0.39, bet_size=0.69, tell=0.79,
        acts_like=0.65), LIKENESS),
    "final-12": Kind(replace(
        AVERAGE, opens=0.64, limps=0.022, raises_limps=0.55, defends=0.87, reraises=0.16,
        stands=0.54, open_size=3.02, calls_with=0.12, raises_with=0.66, bets_with=0.52,
        fears_size=0.069, fears_later=0.09, fears_reraise=0.29, continues=0.13, barrels=0.14,
        stabs=0.003, river_bluffs=5.12, bluff_raises=0.17, bet_size=0.63, tell=0.76,
        acts_like=0.71), LIKENESS),
    "final-13": Kind(replace(
        AVERAGE, opens=0.5, limps=0.007, raises_limps=0.19, defends=0.4, reraises=0.071,
        stands=0.21, all_in_with=0.068, open_size=2.96, calls_with=0.33, raises_with=0.6,
        bets_with=0.51, fears_size=0.058, fears_later=-0.01, fears_reraise=0.23, continues=0.25,
        barrels=0.16, stabs=0.005, river_bluffs=5.28, bluff_raises=0.003, bet_size=0.51, tell=0.85,
        acts_like=0.67), LIKENESS),
    "final-14": Kind(replace(
        AVERAGE, opens=0.86, limps=0.073, raises_limps=0.41, defends=0.69, reraises=0.43,
        stands=0.38, all_in_with=0.082, open_size=2.96, calls_with=0.2, raises_with=0.83,
        bets_with=0.6, fears_size=0.19, fears_later=0.09, fears_reraise=0.36, continues=0.55,
        barrels=0.47, stabs=0.063, river_bluffs=0.76, bluff_raises=0.31, bet_size=0.64, tell=0.81,
        acts_like=0.66), LIKENESS),
    "final-15": Kind(replace(
        AVERAGE, opens=0.34, limps=0.77, raises_limps=0.18, defends=0.87, reraises=0.13,
        stands=0.34, all_in_with=0.024, open_size=3.15, calls_with=0.21, raises_with=0.74,
        bets_with=0.41, fears_size=0.088, fears_later=0.03, fears_reraise=0.22, continues=0.15,
        barrels=0.17, stabs=0.003, river_bluffs=5.8, bluff_raises=0.13, bet_size=0.74, tell=0.71,
        acts_like=0.72), LIKENESS),
    "final-16": MoodyKind(
        replace(
            AVERAGE, opens=0.67, limps=0.025, raises_limps=0.15, defends=0.49, reraises=0.09,
            all_in_with=0.035, open_size=2.98, calls_with=0.45, raises_with=0.84, bets_with=0.73,
            fears_size=0.19, fears_later=0.03, fears_reraise=0.005, continues=0.67, barrels=0.5,
            stabs=0.22, river_bluffs=0.56, bluff_raises=0.08, bet_size=0.66, tell=0.69,
            acts_like=0.7), LIKENESS,
        other=replace(
            AVERAGE, opens=0.14, limps=0.9, raises_limps=0.23, defends=0.8, reraises=0.12,
            stands=0.25, all_in_with=0.008, open_size=2.5, calls_with=0.19, raises_with=0.55,
            bets_with=0.3, fears_size=0.17, fears_later=-0.01, fears_reraise=0.3, continues=0.022,
            barrels=0.29, stabs=0.052, river_bluffs=1.27, bluff_raises=0.37, bet_size=0.77,
            tell=0.65, acts_like=0.74)),
}
