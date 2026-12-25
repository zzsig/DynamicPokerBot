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
        AVERAGE, opens=0.82, limps=0.022, raises_limps=0.35, defends=0.55, reraises=0.21,
        stands=0.4, all_in_with=0.03, open_size=2.98, calls_with=0.33, raises_with=0.9,
        bets_with=0.64, fears_later=0.09, fears_reraise=0.071, continues=0.19, barrels=0.13,
        stabs=0.26, river_bluffs=3.5, bluff_raises=0.16, leads=0.099, traps=0.075,
        flat_calls=0.016, bet_size=0.58, tell=-0.08, acts_like=0.97), LIKENESS),
    "final-26": Kind(replace(
        AVERAGE, opens=0.17, limps=0.71, raises_limps=0.25, defends=0.8, reraises=0.11,
        stands=0.45, all_in_with=0.032, open_size=2.87, calls_with=0.16, raises_with=0.71,
        fears_size=0.056, fears_later=0.09, fears_reraise=0.24, continues=0.14, barrels=0.075,
        stabs=0.099, river_bluffs=2.17, bluff_raises=0.035, leads=0.083, traps=0.17,
        flat_calls=0.42, bet_size=0.56, tell=0.38, acts_like=0.77), LIKENESS),
    "final-27": Kind(replace(
        AVERAGE, opens=0.6, limps=0.47, raises_limps=0.3, defends=0.8, reraises=0.31, stands=0.5,
        all_in_with=0.063, open_size=3.2, calls_with=0.35, raises_with=0.73, bets_with=0.63,
        fears_size=0.094, fears_later=0.0, fears_reraise=0.048, continues=0.71, barrels=0.51,
        stabs=0.18, river_bluffs=0.84, bluff_raises=0.11, leads=0.27, traps=0.29, flat_calls=0.5,
        bet_size=0.62, tell=0.25, acts_like=0.73), LIKENESS),
    "final-28": Kind(replace(
        AVERAGE, opens=0.98, limps=0.14, raises_limps=0.66, defends=0.46, reraises=0.36,
        stands=0.098, all_in_with=0.18, open_size=2.32, calls_with=0.18, raises_with=0.78,
        bets_with=0.8, fears_size=0.15, fears_later=0.14, fears_reraise=0.084, continues=0.84,
        barrels=0.24, stabs=0.3, river_bluffs=2.56, bluff_raises=0.12, leads=0.25, traps=0.009,
        flat_calls=0.2, bet_size=0.53, tell=0.43), LIKENESS),
    "final-29": Kind(replace(
        AVERAGE, limps=0.013, raises_limps=0.097, defends=0.38, reraises=0.12, stands=0.2,
        all_in_with=0.029, open_size=2.84, calls_with=0.34, raises_with=0.78, bets_with=0.7,
        fears_size=0.12, fears_later=0.04, fears_reraise=0.18, continues=0.43, barrels=0.21,
        stabs=0.25, river_bluffs=1.18, bluff_raises=0.13, leads=0.061, traps=0.11, flat_calls=0.61,
        bet_size=0.65, tell=0.43, acts_like=0.66), LIKENESS),
    "final-30": Kind(replace(
        AVERAGE, opens=0.77, limps=0.17, raises_limps=0.64, defends=0.78, reraises=0.17,
        stands=0.77, all_in_with=0.051, open_size=2.83, calls_with=0.25, raises_with=0.75,
        bets_with=0.71, fears_reraise=0.0, continues=0.33, barrels=0.058, stabs=0.37,
        river_bluffs=6.0, bluff_raises=0.066, leads=0.094, traps=0.064, flat_calls=0.27,
        bet_size=0.86, tell=0.17, acts_like=0.77), LIKENESS),
    "final-31": Kind(replace(
        AVERAGE, opens=0.6, limps=0.12, raises_limps=0.14, defends=0.53, reraises=0.13,
        stands=0.41, all_in_with=0.051, open_size=2.74, calls_with=0.19, raises_with=0.73,
        bets_with=0.61, fears_size=0.18, fears_later=0.17, fears_reraise=0.23, continues=0.56,
        barrels=0.19, stabs=0.056, river_bluffs=0.48, bluff_raises=0.024, leads=0.041, traps=0.048,
        flat_calls=0.68, bet_size=0.51, tell=0.7, acts_like=0.62), LIKENESS),
    "final-32": MoodyKind(
        replace(
            AVERAGE, opens=0.4, limps=0.81, raises_limps=0.75, defends=0.97, reraises=0.34,
            stands=0.72, all_in_with=0.04, open_size=2.54, calls_with=0.089, raises_with=0.67,
            bets_with=0.64, fears_size=0.038, fears_later=0.06, fears_reraise=0.19, continues=0.34,
            barrels=0.55, stabs=0.28, river_bluffs=4.27, bluff_raises=0.058, leads=0.077,
            traps=0.19, flat_calls=0.75, bet_size=0.66, tell=0.77, acts_like=0.67), LIKENESS,
        other=replace(
            AVERAGE, opens=0.66, limps=0.15, raises_limps=0.24, defends=0.37, reraises=0.12,
            stands=0.31, all_in_with=0.035, open_size=2.41, calls_with=0.29, raises_with=0.82,
            bets_with=0.66, fears_size=0.054, fears_reraise=0.21, continues=0.19, barrels=0.13,
            stabs=0.33, river_bluffs=1.14, bluff_raises=0.19, leads=0.012, traps=0.14,
            flat_calls=0.15, bet_size=0.61, tell=0.48, acts_like=0.66)),
}
