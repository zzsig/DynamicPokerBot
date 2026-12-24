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


# Each is a random one of the counted people in WEAK-PLAYERS.md, as far as the hands of that person
# show how they play, and nobody chose them for it. The last is two of them: people have moods.
# final-1 to final-8 were used on 2026-12-24 and are gone.
LIKENESS = 0.4  # the people met differ less than those of a practice kind: each is like one person
FINAL = {
    "final-9": Kind(replace(
        AVERAGE, opens=0.1, limps=0.71, raises_limps=0.38, defends=0.79, reraises=0.12,
        stands=0.053, all_in_with=0.005, open_size=2.62, calls_with=0.18, raises_with=0.73,
        bets_with=0.42, fears_size=0.061, fears_later=0.08, fears_reraise=0.22, continues=0.71,
        barrels=0.98, stabs=0.11, river_bluffs=0.66, bluff_raises=0.13, bet_size=0.54, tell=0.86,
        acts_like=0.65), LIKENESS),
    "final-10": Kind(replace(
        AVERAGE, opens=0.31, limps=0.44, raises_limps=0.29, defends=0.82, reraises=0.23,
        stands=0.45, all_in_with=0.035, open_size=2.34, calls_with=0.32, raises_with=0.61,
        bets_with=0.62, fears_size=0.24, fears_later=-0.03, fears_reraise=0.0, continues=0.81,
        barrels=0.98, stabs=0.45, river_bluffs=0.37, bluff_raises=0.1, bet_size=0.63, tell=0.79,
        acts_like=0.67), LIKENESS),
    "final-11": Kind(replace(
        AVERAGE, opens=0.74, limps=0.008, raises_limps=0.37, defends=0.69, reraises=0.34,
        stands=0.5, all_in_with=0.039, open_size=2.99, calls_with=0.2, raises_with=0.81,
        bets_with=0.57, fears_size=0.18, fears_later=0.1, fears_reraise=0.26, continues=0.38,
        barrels=0.72, stabs=0.09, river_bluffs=0.59, bluff_raises=0.21, bet_size=0.68,
        tell=0.87), LIKENESS),
    "final-12": Kind(replace(
        AVERAGE, opens=0.28, limps=0.39, raises_limps=0.24, defends=0.56, reraises=0.041,
        stands=0.088, all_in_with=0.007, open_size=2.32, calls_with=0.2, raises_with=0.76,
        bets_with=0.39, fears_size=0.078, fears_later=0.06, fears_reraise=0.33, continues=0.043,
        barrels=0.006, stabs=0.003, river_bluffs=6.0, bluff_raises=0.12, bet_size=0.55, tell=0.84,
        acts_like=0.72), LIKENESS),
    "final-13": Kind(replace(
        AVERAGE, opens=0.15, limps=0.55, defends=0.65, reraises=0.055, stands=0.14,
        all_in_with=0.021, open_size=3.25, calls_with=0.37, raises_with=0.7, bets_with=0.7,
        fears_size=0.083, fears_later=-0.02, fears_reraise=0.002, continues=0.046, barrels=0.35,
        stabs=0.13, river_bluffs=1.13, bluff_raises=0.003, bet_size=0.69, tell=0.7,
        acts_like=0.74), LIKENESS),
    "final-14": Kind(replace(
        AVERAGE, opens=0.25, limps=0.8, raises_limps=0.16, defends=0.72, reraises=0.17, stands=0.19,
        all_in_with=0.01, open_size=2.71, calls_with=0.26, raises_with=0.83, bets_with=0.69,
        fears_size=0.17, fears_later=0.04, fears_reraise=0.011, continues=0.58, barrels=0.97,
        stabs=0.26, river_bluffs=0.34, bluff_raises=0.063, bet_size=0.53, tell=0.85,
        acts_like=0.67), LIKENESS),
    "final-15": Kind(replace(
        AVERAGE, opens=0.31, limps=0.86, raises_limps=0.2, defends=0.97, reraises=0.098,
        stands=0.25, all_in_with=0.008, open_size=2.39, calls_with=0.23, raises_with=0.85,
        bets_with=0.61, fears_size=0.09, fears_reraise=0.24, continues=0.23, barrels=0.22,
        stabs=0.003, river_bluffs=6.0, bluff_raises=0.059, bet_size=0.64, tell=0.71,
        acts_like=0.7), LIKENESS),
    "final-16": MoodyKind(
        replace(
            AVERAGE, opens=0.52, limps=0.013, raises_limps=0.32, defends=0.53, reraises=0.22,
            stands=0.47, all_in_with=0.051, open_size=2.98, calls_with=0.38, raises_with=0.76,
            bets_with=0.5, fears_size=0.21, fears_later=0.0, fears_reraise=0.031, continues=0.53,
            barrels=0.49, stabs=0.066, river_bluffs=0.99, bluff_raises=0.15, bet_size=0.66,
            tell=0.83, acts_like=0.66), LIKENESS,
        other=replace(
            AVERAGE, opens=0.88, limps=0.044, raises_limps=0.46, defends=0.38, reraises=0.21,
            stands=0.36, all_in_with=0.063, open_size=2.1, calls_with=0.36, raises_with=0.88,
            bets_with=0.48, fears_size=0.24, fears_later=-0.01, fears_reraise=0.21, continues=0.55,
            barrels=0.16, stabs=0.19, river_bluffs=1.61, bluff_raises=0.25, bet_size=0.62, tell=0.8,
            acts_like=0.67)),
}
