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
# numbers in the column "person" of counts.csv.gz, sorted: 92, 199, 356, 709,
# 1843, 2005, 2616, 2739, 3221 (seed 20263).
#
# How often each does something was drawn from what is likely, given their hands and how much people
# differ in general, so a few lucky hands do not become a habit. How much their bet sizes show was
# drawn evenly over what is likely, one in each ninth. The habits were then fitted to that.
LIKENESS = 0.4  # the people met differ less than those of a practice kind: each is like one person
FINAL = {
    "final-33": Kind(replace(
        AVERAGE, opens=0.55, limps=0.037, raises_limps=0.2, defends=0.51, reraises=0.2,
        stands=0.26, all_in_with=0.064, open_size=2.99, calls_with=0.26, bets_with=0.47,
        fears_size=0.08, fears_reraise=0.24, continues=0.51, barrels=0.41, river_bluffs=0.87,
        bluff_raises=0.15, leads=0.083, traps=0.06, flat_calls=0.91, bet_size=0.57, tell=0.63,
        acts_like=0.63, hunches=0.48), LIKENESS),
    "final-34": Kind(replace(
        AVERAGE, opens=0.77, limps=0.07, raises_limps=0.22, defends=0.46, reraises=0.27,
        stands=0.62, all_in_with=0.25, open_size=2.99, raises_with=0.74, bets_with=0.64,
        fears_size=0.22, fears_later=-0.02, fears_reraise=0.17, continues=0.57, barrels=0.49,
        stabs=0.11, river_bluffs=2.0, bluff_raises=0.21, leads=0.047, traps=0.12, flat_calls=0.78,
        bet_size=0.66, tell=0.3, acts_like=0.74, hunches=0.25), LIKENESS),
    "final-35": Kind(replace(
        AVERAGE, opens=0.69, limps=0.009, raises_limps=0.19, defends=0.42, reraises=0.11,
        stands=0.24, all_in_with=0.032, open_size=2.99, calls_with=0.29, raises_with=0.71,
        bets_with=0.54, fears_size=0.15, fears_later=-0.05, fears_reraise=0.16, continues=0.41,
        barrels=0.14, stabs=0.007, river_bluffs=3.75, bluff_raises=0.062, leads=0.033, traps=0.16,
        flat_calls=0.79, bet_size=0.64, tell=0.16, acts_like=0.79, hunches=0.28), LIKENESS),
    "final-36": Kind(replace(
        AVERAGE, opens=0.9, limps=0.052, raises_limps=0.5, defends=0.6, reraises=0.12, stands=0.25,
        all_in_with=0.036, open_size=2.99, calls_with=0.13, raises_with=0.73, bets_with=0.6,
        fears_size=0.095, fears_later=0.04, fears_reraise=0.29, continues=0.56, barrels=0.24,
        stabs=0.23, river_bluffs=1.89, bluff_raises=0.13, leads=0.008, traps=0.067,
        flat_calls=0.87, bet_size=0.65, tell=0.19, acts_like=0.74, hunches=0.45), LIKENESS),
    "final-37": Kind(replace(
        AVERAGE, opens=0.17, limps=0.6, raises_limps=0.12, defends=0.7, reraises=0.066,
        stands=0.48, all_in_with=0.013, open_size=3.39, calls_with=0.24, raises_with=0.67,
        bets_with=0.67, fears_size=0.14, fears_later=-0.01, fears_reraise=0.22, continues=0.47,
        barrels=0.18, stabs=0.082, river_bluffs=1.05, bluff_raises=0.003, leads=0.016, traps=0.19,
        flat_calls=0.98, bet_size=0.39, tell=0.38, acts_like=0.74), LIKENESS),
    "final-38": Kind(replace(
        AVERAGE, opens=0.49, limps=0.53, raises_limps=0.41, defends=0.74, reraises=0.14,
        stands=0.34, all_in_with=0.036, open_size=2.67, calls_with=0.25, raises_with=0.71,
        bets_with=0.49, fears_size=0.12, fears_reraise=0.02, continues=0.41, barrels=0.46,
        stabs=0.27, river_bluffs=0.67, bluff_raises=0.041, leads=0.33, traps=0.15, flat_calls=0.79,
        bet_size=0.52, tell=0.91, acts_like=0.62, hunches=0.48), LIKENESS),
    "final-39": Kind(replace(
        AVERAGE, opens=0.53, limps=0.048, raises_limps=0.18, defends=0.44, reraises=0.22,
        stands=0.33, all_in_with=0.035, open_size=3.52, calls_with=0.27, raises_with=0.71,
        bets_with=0.61, fears_size=0.12, fears_later=-0.04, fears_reraise=0.14, continues=0.44,
        barrels=0.25, stabs=0.17, river_bluffs=1.8, bluff_raises=0.055, leads=0.027, traps=0.084,
        flat_calls=0.89, bet_size=0.7, tell=0.51, hunches=0.29), LIKENESS),
    "final-40": MoodyKind(
        replace(
            AVERAGE, opens=0.35, limps=0.054, raises_limps=0.2, defends=0.58, reraises=0.22,
            stands=0.65, all_in_with=0.068, open_size=3.15, calls_with=0.34, raises_with=0.69,
            bets_with=0.54, fears_size=0.11, fears_later=-0.05, fears_reraise=0.0, continues=0.53,
            barrels=0.18, stabs=0.018, river_bluffs=2.18, bluff_raises=0.098, leads=0.064,
            traps=0.15, flat_calls=0.7, bet_size=0.58, tell=0.6, acts_like=0.69,
            hunches=0.33), LIKENESS,
        other=replace(
            AVERAGE, opens=0.77, limps=0.015, raises_limps=0.39, defends=0.79, reraises=0.13,
            stands=0.35, all_in_with=0.035, open_size=2.09, calls_with=0.12, raises_with=0.69,
            bets_with=0.68, fears_size=0.082, fears_later=0.09, fears_reraise=0.057,
            continues=0.57, barrels=0.17, stabs=0.69, river_bluffs=0.68, bluff_raises=0.009,
            leads=0.029, traps=0.078, flat_calls=0.83, bet_size=0.6, tell=0.58, acts_like=0.66,
            hunches=0.66)),
}
