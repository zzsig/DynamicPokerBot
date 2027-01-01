"""Real people with unusual habits, for practice: `python -m pokerbot.score --set extreme`.

A practice kind in `weak` makes one mistake clearly and otherwise plays much like the average.
These people are unusual in many ways at once. A bot that learns someone's habits has to follow
them that far too, without being misled by the few hands it has seen.

Each is a random one of the tenth of the counted people in WEAK-PLAYERS.md whose habits are the
furthest from the middle person's, over 25 habits together and as far as their hands show. None of
them is in a set for final tests, so the bot may be tuned on them. Their numbers in the column "person"
of counts.csv.gz, in this order: 2959, 1979, 3004, 2620, 48, 2034, 2476, 2311 (seed 20264).

How often each does something was drawn from what is likely, given their hands and how much people
differ in general, so a few lucky hands do not become a habit. The habits were then fitted to that.
"""

from dataclasses import replace

from pokerbot.opponents.weak import AVERAGE, Kind

LIKENESS = 0.4  # the people met differ less than those of a practice kind: each is like one person
EXTREME = {
    "extreme-1": Kind(replace(
        AVERAGE, opens=0.4, limps=0.58, raises_limps=0.34, defends=0.78, reraises=0.32,
        stands=0.44, all_in_with=0.12, open_size=4.28, calls_with=0.039, raises_with=0.73,
        bets_with=0.65, fears_size=0.18, fears_later=0.0, fears_reraise=0.35, continues=0.54,
        barrels=0.3, stabs=0.22, river_bluffs=1.27, bluff_raises=0.2, leads=0.027, traps=0.19,
        flat_calls=0.58, bet_size=0.56, tell=0.61, acts_like=0.67, hunches=0.19), LIKENESS),
    "extreme-2": Kind(replace(
        AVERAGE, opens=0.74, limps=0.029, raises_limps=0.049, defends=0.43, reraises=0.073,
        stands=0.34, all_in_with=0.05, open_size=2.87, calls_with=0.11, raises_with=0.71,
        bets_with=0.8, fears_later=-0.01, fears_reraise=0.51, continues=0.047, barrels=0.004,
        stabs=0.01, river_bluffs=6.0, bluff_raises=0.04, leads=0.017, traps=0.25, flat_calls=0.72,
        bet_size=0.53, tell=0.15, acts_like=0.89, hunches=0.23), LIKENESS),
    "extreme-3": Kind(replace(
        AVERAGE, opens=0.75, limps=0.012, raises_limps=0.42, defends=0.58, stands=0.38,
        all_in_with=0.056, open_size=3.61, calls_with=0.29, raises_with=0.74, bets_with=0.52,
        fears_size=0.27, fears_later=0.04, fears_reraise=0.17, continues=0.61, barrels=0.52,
        stabs=0.38, river_bluffs=0.15, bluff_raises=0.045, leads=0.39, traps=0.095,
        flat_calls=0.86, bet_size=0.42, tell=0.23, acts_like=0.74, hunches=0.71), LIKENESS),
    "extreme-4": Kind(replace(
        AVERAGE, opens=0.38, limps=0.97, raises_limps=0.14, defends=0.6, reraises=0.053,
        stands=0.57, all_in_with=0.012, open_size=2.25, calls_with=0.024, raises_with=0.67,
        bets_with=0.69, fears_size=0.2, fears_reraise=0.44, continues=0.2, barrels=0.037,
        stabs=0.073, river_bluffs=5.96, bluff_raises=0.066, leads=0.023, traps=0.47,
        flat_calls=0.86, bet_size=0.5, tell=0.68, acts_like=0.69, hunches=0.21), LIKENESS),
    "extreme-5": Kind(replace(
        AVERAGE, opens=0.77, limps=0.008, raises_limps=0.34, defends=0.41, reraises=0.18,
        all_in_with=0.11, open_size=3.1, calls_with=0.29, raises_with=0.79, bets_with=0.61,
        fears_size=0.23, fears_later=0.0, fears_reraise=0.0, continues=0.79, barrels=0.38,
        stabs=0.48, river_bluffs=0.3, bluff_raises=0.18, leads=0.21, traps=0.035, flat_calls=0.41,
        bet_size=0.67, tell=0.25, acts_like=0.69, hunches=0.48), LIKENESS),
    "extreme-6": Kind(replace(
        AVERAGE, opens=0.043, limps=0.96, raises_limps=0.17, defends=0.69, reraises=0.1,
        stands=0.91, all_in_with=0.032, calls_with=0.14, raises_with=0.66, bets_with=0.59,
        fears_size=0.2, fears_reraise=0.048, continues=0.45, barrels=0.48, stabs=0.11,
        river_bluffs=0.76, bluff_raises=0.008, leads=0.14, traps=0.26, flat_calls=0.87,
        bet_size=0.61, tell=0.45, acts_like=0.69, hunches=0.33), LIKENESS),
    "extreme-7": Kind(replace(
        AVERAGE, opens=0.89, limps=0.022, raises_limps=0.69, reraises=0.27, stands=0.74,
        all_in_with=0.1, open_size=3.26, calls_with=0.34, raises_with=0.89, bets_with=0.54,
        fears_size=0.18, fears_later=-0.06, fears_reraise=0.13, continues=0.75, barrels=0.28,
        stabs=0.26, river_bluffs=1.5, bluff_raises=0.3, leads=0.077, traps=0.073, flat_calls=0.003,
        bet_size=0.62, tell=0.63, acts_like=0.63, hunches=0.29), LIKENESS),
    "extreme-8": Kind(replace(
        AVERAGE, opens=0.56, limps=0.58, raises_limps=0.34, defends=0.87, reraises=0.16,
        stands=0.61, all_in_with=0.02, open_size=2.98, calls_with=0.098, raises_with=0.76,
        bets_with=0.54, fears_size=0.12, fears_later=0.04, continues=0.89, barrels=0.43,
        stabs=0.55, river_bluffs=1.5, bluff_raises=0.12, leads=0.13, traps=0.083, flat_calls=0.72,
        bet_size=0.45, tell=0.24, acts_like=0.75, hunches=0.41), LIKENESS),
}
