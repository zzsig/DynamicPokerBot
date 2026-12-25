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


# Each is a random one of the counted people in WEAK-PLAYERS.md, not used in a set before. The last
# is two of them, because people have moods. Five come from everyone, and four from the tenth who
# most check or only call with great hands and bet with nothing, as far as their hands show. Their
# numbers in the column "person" of counts.csv.gz, sorted: 639, 726, 952, 1306,
# 1945, 2321, 2370, 2486, 2925 (seed 20261).
#
# How often each does something was drawn from what is likely, given their hands and how much people
# differ in general, so a few lucky hands do not become a habit. How much their bet sizes show was
# drawn evenly over what is likely, one in each ninth. The habits were then fitted to that.
LIKENESS = 0.4  # the people met differ less than those of a practice kind: each is like one person
FINAL = {
    "final-17": Kind(replace(
        AVERAGE, opens=0.45, limps=0.98, raises_limps=0.39, defends=0.89, reraises=0.12,
        stands=0.43, all_in_with=0.018, open_size=2.26, calls_with=0.26, raises_with=0.71,
        bets_with=0.44, fears_size=0.075, fears_later=0.04, fears_reraise=0.054, continues=0.46,
        barrels=0.46, stabs=0.15, river_bluffs=0.89, bluff_raises=0.016, leads=0.21, traps=0.14,
        flat_calls=0.46, bet_size=0.41, tell=0.53), LIKENESS),
    "final-18": Kind(replace(
        AVERAGE, opens=0.45, limps=0.3, raises_limps=0.35, defends=0.72, reraises=0.14,
        stands=0.55, all_in_with=0.053, open_size=2.61, calls_with=0.38, raises_with=0.76,
        bets_with=0.59, fears_size=0.14, fears_later=0.05, fears_reraise=0.0, continues=0.32,
        barrels=0.15, stabs=0.019, river_bluffs=0.93, bluff_raises=0.048, leads=0.035, traps=0.042,
        flat_calls=0.18, bet_size=0.69, tell=0.11, acts_like=0.74), LIKENESS),
    "final-19": Kind(replace(
        AVERAGE, opens=0.4, limps=0.052, raises_limps=0.25, defends=0.46, reraises=0.055,
        all_in_with=0.012, open_size=2.98, calls_with=0.21, raises_with=0.78, bets_with=0.61,
        fears_size=0.079, fears_later=0.03, fears_reraise=0.21, continues=0.13, barrels=0.19,
        stabs=0.11, river_bluffs=2.21, bluff_raises=0.11, leads=0.012, traps=0.18, bet_size=0.54,
        tell=0.01, acts_like=0.9), LIKENESS),
    "final-20": Kind(replace(
        AVERAGE, opens=0.66, limps=0.02, raises_limps=0.34, defends=0.64, reraises=0.17,
        stands=0.47, all_in_with=0.089, open_size=2.68, calls_with=0.2, raises_with=0.68,
        bets_with=0.69, fears_size=0.058, fears_later=0.14, fears_reraise=0.14, continues=0.74,
        barrels=0.56, stabs=0.32, river_bluffs=4.12, bluff_raises=0.12, leads=0.013, traps=0.088,
        flat_calls=0.5, bet_size=0.51, tell=0.29, acts_like=0.66), LIKENESS),
    "final-21": Kind(replace(
        AVERAGE, opens=0.47, limps=0.66, raises_limps=0.3, defends=0.86, reraises=0.19,
        stands=0.47, all_in_with=0.034, open_size=3.24, calls_with=0.12, raises_with=0.68,
        bets_with=0.65, fears_size=0.098, fears_later=0.1, fears_reraise=0.18, continues=0.27,
        barrels=0.28, stabs=0.006, river_bluffs=3.3, bluff_raises=0.02, leads=0.024, traps=0.17,
        flat_calls=0.51, bet_size=0.78, tell=0.97, acts_like=0.6), LIKENESS),
    "final-22": Kind(replace(
        AVERAGE, opens=0.75, limps=0.16, raises_limps=0.25, defends=0.73, reraises=0.046,
        stands=0.31, all_in_with=0.019, open_size=2.49, calls_with=0.16, raises_with=0.71,
        bets_with=0.66, fears_size=0.1, fears_later=0.17, fears_reraise=0.15, continues=0.46,
        barrels=0.38, stabs=0.5, river_bluffs=1.77, bluff_raises=0.004, leads=0.1, traps=0.022,
        flat_calls=0.62, bet_size=0.47, tell=0.59, acts_like=0.65), LIKENESS),
    "final-23": Kind(replace(
        AVERAGE, opens=0.52, limps=0.47, raises_limps=0.32, defends=0.81, reraises=0.25,
        stands=0.54, all_in_with=0.05, open_size=3.0, calls_with=0.23, raises_with=0.78,
        bets_with=0.59, fears_size=0.098, fears_later=0.01, fears_reraise=0.038, continues=0.51,
        barrels=0.35, stabs=0.071, river_bluffs=2.55, bluff_raises=0.17, leads=0.18, traps=0.13,
        flat_calls=0.29, bet_size=0.76, tell=0.11, acts_like=0.83), LIKENESS),
    "final-24": MoodyKind(
        replace(
            AVERAGE, opens=0.91, limps=0.024, raises_limps=0.42, defends=0.46, reraises=0.18,
            stands=0.21, all_in_with=0.089, open_size=2.99, calls_with=0.32, raises_with=0.77,
            bets_with=0.72, fears_size=0.16, fears_later=0.09, fears_reraise=0.081, continues=0.73,
            barrels=0.31, stabs=0.1, river_bluffs=0.72, bluff_raises=0.087, leads=0.12,
            traps=0.087, flat_calls=0.33, bet_size=0.66, tell=0.25, acts_like=0.7), LIKENESS,
        other=replace(
            AVERAGE, opens=0.71, limps=0.59, raises_limps=0.78, defends=0.86, reraises=0.22,
            stands=0.73, all_in_with=0.047, open_size=2.61, calls_with=0.22, raises_with=0.7,
            bets_with=0.59, fears_size=0.074, fears_later=0.11, fears_reraise=0.0, continues=0.57,
            barrels=0.26, stabs=0.11, river_bluffs=1.78, bluff_raises=0.018, leads=0.1, traps=0.12,
            flat_calls=0.52, bet_size=0.84, tell=0.19, acts_like=0.71)),
}
