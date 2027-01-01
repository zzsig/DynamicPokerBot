"""STOP: do not read this file if you work on how the bot plays or adapts.

These weak players are kept for final tests with `python -m pokerbot.score --set final`. A test on
them only means something while nobody has tuned the bot to them, so they have no telling names, and
notes, pull requests and messages must not say how they play. Tune on `weak.PRACTICE` instead.
"""

from dataclasses import dataclass, field, replace
from random import Random

from pokerbot.opponents.weak import AVERAGE, Habits, Kind, Person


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
# numbers in the column "person" of counts.csv.gz, sorted: 242, 472, 628, 1470,
# 1567, 2549, 3040, 3143, 3185 (seed 20266).
#
# How often each does something was drawn from what is likely, given their hands and how much people
# differ in general, so a few lucky hands do not become a habit. How much their bet sizes show was
# drawn evenly over what is likely, one in each ninth. The habits were then fitted to that.
LIKENESS = 0.4  # the people met differ less than those of a practice kind: each is like one person
FINAL = {
    "final-49": Kind(replace(
        AVERAGE, limps=0.27, raises_limps=0.3, defends=0.33, reraises=0.11, stands=0.39,
        all_in_with=0.034, open_size=2.88, calls_with=0.38, raises_with=0.71, bets_with=0.56,
        fears_size=0.21, fears_later=-0.02, fears_reraise=0.09, continues=0.67, barrels=0.24,
        stabs=0.56, river_bluffs=0.47, bluff_raises=0.028, leads=0.2, traps=0.089, flat_calls=0.98,
        bet_size=0.58, tell=0.21, acts_like=0.69, hunches=0.54), LIKENESS),
    "final-50": Kind(replace(
        AVERAGE, opens=0.63, limps=0.02, raises_limps=0.18, defends=0.47, reraises=0.14,
        stands=0.28, all_in_with=0.1, open_size=2.98, calls_with=0.31, raises_with=0.77,
        bets_with=0.61, fears_size=0.078, fears_later=-0.01, fears_reraise=0.6, continues=0.39,
        barrels=0.35, stabs=0.33, river_bluffs=1.11, bluff_raises=0.23, leads=0.094, traps=0.18,
        flat_calls=0.93, bet_size=0.5, tell=0.86, acts_like=0.63, hunches=0.47), LIKENESS),
    "final-51": Kind(replace(
        AVERAGE, opens=0.53, limps=0.066, raises_limps=0.34, defends=0.63, reraises=0.11,
        stands=0.57, all_in_with=0.087, open_size=2.97, calls_with=-0.055, raises_with=0.71,
        bets_with=0.59, fears_size=0.24, fears_later=0.13, fears_reraise=0.19, continues=0.3,
        barrels=0.077, stabs=0.004, river_bluffs=0.18, bluff_raises=0.01, leads=0.13, traps=0.1,
        flat_calls=0.73, bet_size=0.54, tell=0.44, acts_like=0.66, hunches=0.61), LIKENESS),
    "final-52": Kind(replace(
        AVERAGE, opens=0.61, limps=0.05, raises_limps=0.18, defends=0.42, reraises=0.18,
        stands=0.49, all_in_with=0.052, open_size=2.99, calls_with=0.35, raises_with=0.75,
        bets_with=0.6, fears_size=0.22, fears_later=-0.06, fears_reraise=0.015, continues=0.51,
        barrels=0.47, stabs=0.28, river_bluffs=1.28, bluff_raises=0.084, leads=0.064, traps=0.044,
        flat_calls=0.86, bet_size=0.7, tell=0.74, acts_like=0.66, hunches=0.28), LIKENESS),
    "final-53": Kind(replace(
        AVERAGE, opens=0.72, limps=0.008, raises_limps=0.5, defends=0.78, reraises=0.26,
        stands=0.65, all_in_with=0.073, open_size=3.04, calls_with=0.046, raises_with=0.64,
        bets_with=0.61, fears_size=0.25, fears_later=-0.01, fears_reraise=0.42, continues=0.6,
        barrels=0.34, stabs=0.15, river_bluffs=5.95, bluff_raises=0.021, leads=0.009, traps=0.22,
        flat_calls=0.98, bet_size=0.56, tell=0.48, acts_like=0.67, hunches=0.16), LIKENESS),
    "final-54": Kind(replace(
        AVERAGE, opens=0.54, limps=0.44, raises_limps=0.37, defends=0.88, reraises=0.11,
        stands=0.71, all_in_with=0.048, open_size=2.91, calls_with=0.015, raises_with=0.67,
        bets_with=0.62, fears_size=0.15, fears_later=0.02, fears_reraise=0.26, continues=0.38,
        barrels=0.38, stabs=0.18, river_bluffs=5.97, bluff_raises=0.076, leads=0.079, traps=0.25,
        flat_calls=0.91, bet_size=0.61, tell=-0.08, acts_like=0.98, hunches=0.2), LIKENESS),
    "final-55": Kind(replace(
        AVERAGE, opens=0.39, limps=0.56, raises_limps=0.31, defends=0.92, reraises=0.17,
        stands=0.73, all_in_with=0.051, open_size=2.39, calls_with=-0.013, raises_with=0.66,
        bets_with=0.67, fears_size=0.21, fears_later=0.1, fears_reraise=0.39, continues=0.36,
        barrels=0.25, stabs=0.18, river_bluffs=1.1, bluff_raises=0.055, leads=0.031, traps=0.25,
        flat_calls=0.93, bet_size=0.44, tell=0.51, acts_like=0.72, hunches=0.54), LIKENESS),
    "final-56": MoodyKind(
        replace(
            AVERAGE, opens=0.41, limps=0.063, raises_limps=0.22, defends=0.58, reraises=0.23,
            stands=0.38, all_in_with=0.024, open_size=2.97, calls_with=0.23, raises_with=0.67,
            bets_with=0.56, fears_size=0.092, fears_reraise=0.0, continues=0.55, barrels=0.16,
            stabs=0.43, river_bluffs=0.85, bluff_raises=0.03, leads=0.12, traps=0.079,
            flat_calls=0.75, tell=0.21, acts_like=0.72, hunches=0.46), LIKENESS,
        other=replace(
            AVERAGE, opens=0.58, limps=0.009, raises_limps=0.39, defends=0.46, reraises=0.29,
            stands=0.56, all_in_with=0.061, open_size=2.98, calls_with=0.2, raises_with=0.74,
            bets_with=0.66, fears_size=0.14, fears_later=0.0, fears_reraise=0.018, continues=0.58,
            barrels=0.37, stabs=0.41, river_bluffs=0.99, bluff_raises=0.13, leads=0.028,
            traps=0.12, flat_calls=0.84, bet_size=0.6, tell=0.41, acts_like=0.7, hunches=0.36)),
}
