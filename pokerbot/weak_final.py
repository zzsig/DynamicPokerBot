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
# numbers in the column "person" of counts.csv.gz, sorted: 520, 577, 1538, 2020,
# 2084, 2514, 2535, 2666, 3073 (seed 20262).
#
# How often each does something was drawn from what is likely, given their hands and how much people
# differ in general, so a few lucky hands do not become a habit. How much their bet sizes show was
# drawn evenly over what is likely, one in each ninth. The habits were then fitted to that.
LIKENESS = 0.4  # the people met differ less than those of a practice kind: each is like one person
FINAL = {
    "final-25": Kind(replace(
        AVERAGE, opens=0.82, limps=0.02, raises_limps=0.37, defends=0.55, reraises=0.21,
        stands=0.4, all_in_with=0.032, open_size=2.98, calls_with=0.29, raises_with=0.86,
        bets_with=0.57, fears_size=0.14, fears_later=0.03, fears_reraise=0.11, continues=0.17,
        barrels=0.11, stabs=0.24, river_bluffs=2.75, bluff_raises=0.17, leads=0.093, traps=0.1,
        flat_calls=0.21, bet_size=0.58, tell=-0.05, acts_like=0.94), LIKENESS),
    "final-26": Kind(replace(
        AVERAGE, opens=0.17, limps=0.71, raises_limps=0.25, defends=0.8, reraises=0.11,
        stands=0.47, all_in_with=0.031, open_size=2.87, calls_with=0.009, raises_with=0.68,
        bets_with=0.61, fears_size=0.12, fears_later=0.02, fears_reraise=0.31, continues=0.15,
        barrels=0.089, stabs=0.097, river_bluffs=2.17, bluff_raises=0.044, leads=0.077, traps=0.19,
        flat_calls=0.8, bet_size=0.56, tell=0.38, acts_like=0.7), LIKENESS),
    "final-27": Kind(replace(
        AVERAGE, opens=0.6, limps=0.47, raises_limps=0.3, defends=0.8, reraises=0.31, stands=0.5,
        all_in_with=0.062, open_size=3.2, calls_with=0.32, raises_with=0.71, bets_with=0.65,
        fears_size=0.16, fears_later=-0.1, fears_reraise=0.075, continues=0.72, barrels=0.52,
        stabs=0.18, river_bluffs=1.22, bluff_raises=0.12, leads=0.26, traps=0.3, flat_calls=0.86,
        bet_size=0.61, tell=0.31, acts_like=0.71), LIKENESS),
    "final-28": Kind(replace(
        AVERAGE, opens=0.98, limps=0.13, raises_limps=0.66, defends=0.45, reraises=0.35,
        stands=0.11, all_in_with=0.19, open_size=2.32, calls_with=0.083, raises_with=0.75,
        bets_with=0.71, fears_size=0.21, fears_later=0.09, continues=0.84, barrels=0.21,
        stabs=0.27, river_bluffs=2.36, bluff_raises=0.14, leads=0.24, traps=0.066, flat_calls=0.59,
        bet_size=0.53, tell=0.44, acts_like=0.69), LIKENESS),
    "final-29": Kind(replace(
        AVERAGE, limps=0.013, raises_limps=0.099, defends=0.37, reraises=0.12, stands=0.2,
        all_in_with=0.031, open_size=2.84, calls_with=0.28, raises_with=0.76, bets_with=0.69,
        fears_later=-0.02, fears_reraise=0.29, continues=0.43, barrels=0.21, stabs=0.24,
        river_bluffs=1.2, bluff_raises=0.14, leads=0.06, traps=0.11, flat_calls=0.91,
        bet_size=0.64, tell=0.49, acts_like=0.67), LIKENESS),
    "final-30": Kind(replace(
        AVERAGE, opens=0.77, limps=0.17, raises_limps=0.64, defends=0.77, reraises=0.17,
        stands=0.77, all_in_with=0.051, open_size=2.83, calls_with=0.19, bets_with=0.64,
        fears_later=-0.04, fears_reraise=0.0, continues=0.31, barrels=0.033, stabs=0.34,
        river_bluffs=6.0, bluff_raises=0.081, leads=0.092, traps=0.11, flat_calls=0.69,
        bet_size=0.83, tell=0.21, acts_like=0.82), LIKENESS),
    "final-31": Kind(replace(
        AVERAGE, opens=0.61, limps=0.12, raises_limps=0.14, defends=0.54, reraises=0.14,
        stands=0.42, all_in_with=0.052, open_size=2.74, calls_with=0.072, raises_with=0.7,
        bets_with=0.62, fears_size=0.24, fears_later=0.15, fears_reraise=0.34, continues=0.56,
        barrels=0.19, stabs=0.052, river_bluffs=0.45, bluff_raises=0.026, leads=0.04, traps=0.055,
        flat_calls=0.92, bet_size=0.51, tell=0.74, acts_like=0.64), LIKENESS),
    "final-32": MoodyKind(
        replace(
            AVERAGE, opens=0.39, limps=0.81, raises_limps=0.76, defends=0.97, reraises=0.34,
            stands=0.72, all_in_with=0.042, open_size=2.54, calls_with=-0.15, raises_with=0.64,
            bets_with=0.65, fears_size=0.11, fears_later=-0.1, fears_reraise=0.34, continues=0.34,
            barrels=0.56, stabs=0.29, river_bluffs=3.71, bluff_raises=0.064, leads=0.078,
            traps=0.2, flat_calls=0.95, bet_size=0.66, tell=0.73, acts_like=0.65), LIKENESS,
        other=replace(
            AVERAGE, opens=0.66, limps=0.15, raises_limps=0.24, defends=0.37, reraises=0.12,
            stands=0.31, all_in_with=0.035, open_size=2.41, calls_with=0.25, raises_with=0.77,
            bets_with=0.66, fears_size=0.065, fears_later=0.02, fears_reraise=0.3, continues=0.19,
            barrels=0.14, stabs=0.32, river_bluffs=0.92, bluff_raises=0.21, leads=0.01, traps=0.17,
            flat_calls=0.67, bet_size=0.62, tell=0.55, acts_like=0.67)),
}
