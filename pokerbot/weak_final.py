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

    def __init__(self, habits: Habits, other: Habits, every: int, lasts: int, first: int,
                 name: str = ""):
        super().__init__(habits, name)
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
                     first=rng.randint(10, 60), name=name)


# Each is a random one of the counted people in WEAK-PLAYERS.md, not used in a set before. The last
# is two of them, because people have moods. Five come from everyone, and four from the tenth who
# most check or only call with great hands and bet with nothing, as far as their hands show. Their
# numbers in the column "person" of counts.csv.gz, sorted: 118, 773, 983, 1046,
# 1355, 2007, 2190, 2845, 3017 (seed 20265).
#
# How often each does something was drawn from what is likely, given their hands and how much people
# differ in general, so a few lucky hands do not become a habit. How much their bet sizes show was
# drawn evenly over what is likely, one in each ninth. The habits were then fitted to that.
LIKENESS = 0.4  # the people met differ less than those of a practice kind: each is like one person
FINAL = {
    "final-41": Kind(replace(
        AVERAGE, opens=0.61, limps=0.004, raises_limps=0.12, defends=0.36, reraises=0.081,
        stands=0.33, all_in_with=0.077, open_size=2.99, calls_with=0.25, bets_with=0.67,
        fears_size=0.21, fears_later=-0.09, fears_reraise=0.014, continues=0.48, barrels=0.2,
        stabs=0.21, river_bluffs=1.95, bluff_raises=0.064, leads=0.027, traps=0.064,
        flat_calls=0.67, bet_size=0.68, tell=0.09, acts_like=0.87, hunches=0.13), LIKENESS),
    "final-42": Kind(replace(
        AVERAGE, opens=0.21, limps=0.59, raises_limps=0.31, defends=0.6, stands=0.41,
        all_in_with=0.022, open_size=2.45, calls_with=0.042, bets_with=0.44, fears_size=0.3,
        fears_later=0.06, fears_reraise=0.48, continues=0.6, barrels=0.31, stabs=0.057,
        river_bluffs=0.5, bluff_raises=0.041, leads=0.53, traps=0.19, flat_calls=0.92,
        bet_size=0.49, tell=0.67, acts_like=0.66, hunches=0.44), LIKENESS),
    "final-43": Kind(replace(
        AVERAGE, opens=0.67, limps=0.016, raises_limps=0.14, defends=0.32, reraises=0.19,
        stands=0.42, all_in_with=0.055, open_size=2.98, calls_with=0.2, raises_with=0.79,
        bets_with=0.6, fears_size=0.16, fears_later=-0.01, fears_reraise=0.31, continues=0.59,
        barrels=0.32, stabs=0.44, river_bluffs=1.38, bluff_raises=0.28, leads=0.009, traps=0.085,
        flat_calls=0.86, bet_size=0.54, tell=0.34, acts_like=0.67, hunches=0.33), LIKENESS),
    "final-44": Kind(replace(
        AVERAGE, opens=0.4, limps=0.71, raises_limps=0.4, defends=0.83, reraises=0.26, stands=0.94,
        all_in_with=0.068, open_size=3.65, calls_with=0.16, raises_with=0.73, bets_with=0.72,
        fears_size=0.22, fears_reraise=0.069, continues=0.25, barrels=0.29, stabs=0.06,
        river_bluffs=1.11, bluff_raises=0.073, leads=0.17, traps=0.15, flat_calls=0.76,
        bet_size=0.5, tell=0.25, acts_like=0.78, hunches=0.37), LIKENESS),
    "final-45": Kind(replace(
        AVERAGE, limps=0.013, raises_limps=0.13, defends=0.28, reraises=0.37, stands=0.34,
        all_in_with=0.084, open_size=4.31, calls_with=0.033, raises_with=0.71, bets_with=0.59,
        fears_size=0.14, fears_later=0.04, fears_reraise=0.32, continues=0.51, barrels=0.29,
        stabs=0.13, river_bluffs=0.93, bluff_raises=0.092, leads=0.034, traps=0.12,
        flat_calls=0.93, bet_size=0.65, tell=0.26, hunches=0.32), LIKENESS),
    "final-46": Kind(replace(
        AVERAGE, opens=0.37, limps=0.22, raises_limps=0.26, defends=0.77, reraises=0.22,
        stands=0.38, all_in_with=0.022, open_size=3.54, calls_with=0.28, bets_with=0.48,
        fears_size=0.15, fears_later=-0.03, continues=0.48, barrels=0.42, stabs=0.026,
        river_bluffs=1.59, bluff_raises=0.065, leads=0.28, traps=0.16, flat_calls=0.91,
        bet_size=0.6, tell=0.58, hunches=0.35), LIKENESS),
    "final-47": Kind(replace(
        AVERAGE, opens=0.61, limps=0.024, raises_limps=0.2, defends=0.63, reraises=0.18,
        stands=0.64, all_in_with=0.026, open_size=2.99, calls_with=0.22, raises_with=0.74,
        bets_with=0.66, fears_size=0.18, fears_later=-0.01, fears_reraise=0.055, continues=0.47,
        barrels=0.1, stabs=0.39, river_bluffs=1.97, bluff_raises=0.16, leads=0.078, traps=0.19,
        flat_calls=0.85, bet_size=0.55, tell=0.26, acts_like=0.73, hunches=0.36), LIKENESS),
    "final-48": MoodyKind(
        replace(
            AVERAGE, opens=0.56, limps=0.13, raises_limps=0.38, defends=0.65, reraises=0.21,
            stands=0.77, all_in_with=0.066, open_size=3.04, calls_with=0.12, raises_with=0.67,
            bets_with=0.7, fears_later=-0.01, fears_reraise=0.25, continues=0.088, barrels=0.004,
            stabs=0.003, river_bluffs=6.0, bluff_raises=0.01, leads=0.01, traps=0.25,
            flat_calls=0.73, bet_size=0.61, tell=0.97, acts_like=0.6, hunches=0.22), LIKENESS,
        other=replace(
            AVERAGE, opens=0.61, limps=0.017, raises_limps=0.27, defends=0.91, stands=0.82,
            open_size=2.48, calls_with=0.11, raises_with=0.66, bets_with=0.45, fears_size=0.28,
            fears_later=-0.08, fears_reraise=0.087, continues=0.34, barrels=0.45, stabs=0.003,
            river_bluffs=6.0, bluff_raises=0.02, leads=0.095, traps=0.14, flat_calls=0.8,
            bet_size=0.54, tell=0.55, acts_like=0.69, hunches=0.07)),
}
