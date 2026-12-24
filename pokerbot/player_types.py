"""Common types of player, so that the bot can recognize one within a few hands.

A type says how often such players bet, raise, call and fold in each kind of spot. Each type covers a
range of players, so it stands for `SAMPLES` different sets of habits in every spot. One further type
plays the baseline, perhaps with a leak.

`opponent_model.TypeModel` learns which type an opponent is and, within it, which habits they have.

The types come from counts of real people: 3,228 who each played 100 to 499 two-player no-limit hands
for up to $1 and $2 in 2009, 706,051 hands in all. They are the eight groups that explain those counts
best. Source: Juho Kim, A Dataset of Poker Hand Histories, doi 10.5281/zenodo.24632964, CC BY 4.0. No
test opponent of `opponents`, `practice` or `weak` was used.
"""

from functools import lru_cache
from statistics import NormalDist

import numpy as np

from pokerbot.public import FOLD_, PASSIVE_, RAISE_
from pokerbot.table import STREETS

NEAR_BASELINE = "plays close to the standard strategy"
# The spots in which a player's habits are taken to be unrelated, apart from what the type says.
BLIND, LIMPED, RAISED, RERAISED = "blind", "limped", "raised", "reraised"  # before the flop
LEADS, KEEPS_ON, STABS = "leads", "keeps on", "stabs"  # free to check after it
BET, BET_AGAIN = "bet", "bet again"  # facing a bet, or a raise, after it
SPOTS = (BLIND, LIMPED, RAISED, RERAISED, LEADS, KEEPS_ON, STABS, BET, BET_AGAIN)
FREE = (LIMPED, LEADS, KEEPS_ON, STABS)

# Each type and how many in 100 people are of it.
TYPES = {
    "raises often, but folds to raises": 20,
    "folds too much": 18,
    "raises often and rarely folds": 15,
    "checks and calls, but rarely raises": 15,
    "only calls at first, then bets": 15,
    "calls too much": 8,
    "calls nearly everything before the flop": 6,
    "raises nearly every hand": 2,
}
# How often people of each type, in the order above, do something when they can, in %. The first
# column is how much people of one type differ, as a standard deviation in log odds.
RAISES = {
    (BLIND, "preflop"): (0.67, 70, 64, 67, 35, 47, 47, 12, 98),
    (LIMPED, "preflop"): (0.60, 27, 22, 33, 21, 34, 38, 19, 35),
    (RAISED, "preflop"): (0.55, 16, 12, 16, 7, 13, 16, 6, 21),
    (RERAISED, "preflop"): (0.61, 7, 7, 7, 7, 7, 7, 7, 7),
    (LEADS, "flop"): (0.64, 71, 62, 59, 52, 69, 57, 74, 72),
    (KEEPS_ON, "turn"): (0.39, 48, 41, 45, 43, 62, 49, 73, 45),
    (KEEPS_ON, "river"): (0.40, 43, 36, 45, 45, 58, 49, 69, 40),
    (STABS, "flop"): (0.73, 10, 13, 8, 18, 30, 19, 28, 14),
    (STABS, "turn"): (0.48, 31, 24, 25, 21, 38, 20, 27, 31),
    (STABS, "river"): (0.51, 27, 22, 30, 29, 44, 30, 42, 28),
    (BET, "flop"): (0.47, 20, 11, 15, 8, 15, 10, 8, 18),
    (BET, "turn"): (0.45, 13, 7, 11, 6, 12, 8, 7, 11),
    (BET, "river"): (0.40, 8, 5, 10, 9, 10, 9, 13, 8),
    (BET_AGAIN, "flop"): (0.45, 12, 12, 12, 12, 12, 12, 12, 12),
}
FOLDS = {
    (BLIND, "preflop"): (1.39, 100, 97, 96, 47, 50, 37, 18, 88),  # if they do not raise
    (RAISED, "preflop"): (0.48, 57, 56, 40, 43, 38, 22, 29, 46),
    (RERAISED, "preflop"): (0.71, 51, 48, 27, 37, 36, 13, 16, 55),
    (BET, "flop"): (0.31, 42, 56, 40, 48, 44, 41, 41, 43),
    (BET, "turn"): (0.31, 43, 54, 38, 44, 41, 36, 34, 49),
    (BET, "river"): (0.31, 52, 60, 48, 53, 53, 51, 48, 55),
    (BET_AGAIN, "flop"): (0.42, 42, 39, 35, 36, 41, 33, 39, 44),
}
SAMPLES = 120  # sets of habits for each type in each spot
ODD_SHARE = 0.15  # the share of them that differ `ODD_TIMES` as much, for one untypical habit
ODD_TIMES = 3
STEPS = 40  # strengths, from 0 to 1, are rounded to this many steps
_MIDDLE = (np.arange(STEPS) + 0.5) / STEPS
# People hold better hands than any two cards in some spots. A share of `x ** HELD` of theirs is weaker
# than strength `x`.
HELD = {BLIND: 1.0, LIMPED: 1.0, RAISED: 1.0, RERAISED: 1.4, LEADS: 1.4, KEEPS_ON: 1.6, STABS: 1.1,
        BET: 1.1, BET_AGAIN: 1.6}
# How people of all types react to the size of a bet or raise. Sizes are on a scale where 0 stands for the
# price of a bet of the pot, and 1 more for twice the price. For each spot: the size that `RAISES` and
# `FOLDS` hold for, how much the log odds of folding grow with each step, and the size from which they
# hardly grow any more.
SIZES = {RAISED: (-0.2, 0.45, 2.5), RERAISED: (-0.1, 1.0, 2.3), BET: (-0.8, 0.7, 1.5),
         BET_AGAIN: (-1.1, 0.55, 0.3)}
RAISES_FALL = 0.5  # how much the log odds of raising fall with each step
# Someone who only called before the flop folds less and raises less when that is raised (in log odds).
LIMPER_FOLDS, LIMPER_RAISES = -0.7, -1.2
RARELY = 0.004  # nobody is certain to take or avoid a legal action
# The highest share of bets and raises that are bluffs.
MOST_BLUFFS = {BLIND: 0.3, LIMPED: 0.4, RAISED: 0.3, RERAISED: 0.3, LEADS: 0.8, KEEPS_ON: 0.7,
               STABS: 0.8, BET: 0.4, BET_AGAIN: 0.3}
LEAKS = 60  # sets of habits in each spot for players near the baseline


def spot_of(situation: str) -> str:
    """The spot that a `PublicState.situation` belongs to."""
    street, _, rest = situation.partition(" ")
    if street == "preflop":
        return {"blind": BLIND, "free": LIMPED}.get(rest, RERAISED if rest.startswith("raised")
                                                    else RAISED)
    if rest.startswith("free"):
        return STABS if rest != "free after raising" else LEADS if street == "flop" else KEEPS_ON
    return BET_AGAIN if rest.startswith("raised") else BET


def size_step(cost: float) -> float:
    """The size of the bet that makes calling cost `cost`, on the scale of `SIZES`, in quarter steps."""
    if cost <= 0:
        return 0.0
    pots = cost / max(1 - 2 * cost, 1e-9)
    return round(4 * min(max(np.log2(pots), -3.0), 2.5)) / 4


class PlayerTypes:
    """The habits that each type may have. They never change, so all opponents share them."""

    def __init__(self, prior):
        self.prior = prior
        self.names = [*TYPES, NEAR_BASELINE]
        rng = np.random.default_rng(1)
        grid = (np.arange(SAMPLES) + 0.5) / SAMPLES
        normal = np.array([NormalDist().inv_cdf(share) for share in grid])
        odd = np.where(np.arange(SAMPLES) < round(ODD_SHARE * SAMPLES), ODD_TIMES, 1)

        def mixed(steps):
            """Even steps in a random order for each type, so that few samples cover the range."""
            return np.stack([rng.permutation(steps) for _ in TYPES])

        self._habits = {spot: {
            "folds": mixed(normal) * odd, "raises": mixed(normal) * odd,  # against their type
            "bluffs": mixed(grid * MOST_BLUFFS[spot]),  # the share of raises with worse hands
            "scared": mixed(0.5 + grid),  # how much of that reaction to the size they show
            "random": mixed(0.2 * grid)[:, :, None],  # how often folding ignores the cards
            "blur": mixed(0.02 + 0.1 * grid)[:, :, None],  # how blurred the limits are
            "keen": mixed(0.6 + 0.4 * grid),  # the chance of raising with a good enough hand
        } for spot in SPOTS}
        # Leaks are factors on how often they fold and raise, compared with calling. In every spot
        # half of the samples have none.
        leaks = np.exp(rng.normal(0, 0.8, (len(SPOTS), LEAKS, 2)))
        leaks[:, :LEAKS // 2] = 1
        self._leaks = dict(zip(SPOTS, leaks))
        self._tables = {}

    def __deepcopy__(self, memo):
        return self

    def rules(self, situation: str, cost: float) -> np.ndarray:
        """The three chances (first axis) for each type, sample and step of strength.

        `cost` is the price of calling, as in `public.price`. The baseline type is left out.
        """
        key = situation, size_step(cost)
        if key not in self._tables:
            self._tables[key] = self._rules(*key)
        return self._tables[key]

    def _rules(self, situation, size):
        spot, street = spot_of(situation), situation.split()[0]
        if spot == BET_AGAIN:
            street = "flop"  # too rare to count for each street
        habits = self._habits[spot]
        place = _MIDDLE ** HELD[spot]  # among the hands that people hold here

        def above(limit):
            return 1 / (1 + np.exp(np.clip((limit[:, :, None] - place) / habits["blur"], -50, 50)))

        def how_often(table, habit, more):
            spread, *usual = table[spot, street]
            usual = np.clip(np.array(usual) / 100, 0.005, 0.995)[:, None]
            return 1 / (1 + (1 / usual - 1) * np.exp(-spread * habits[habit] - more))

        dearer = scared = 0.0
        if spot in SIZES:
            usual, scared, most = SIZES[spot]
            dearer, scared = size - usual, scared * habits["scared"] * (min(size, most) - usual)
        limped = "limped" in situation
        up = np.zeros((len(TYPES), SAMPLES, STEPS))
        raises = how_often(RAISES, "raises", LIMPER_RAISES * limped - RAISES_FALL * dearer)
        if "all-in" not in situation:
            good = np.minimum(raises * (1 - habits["bluffs"]) / habits["keen"], 0.98)
            bluffs = np.minimum(raises * habits["bluffs"] / (1 - good), 0.98)[:, :, None]
            strong = above(1 - good)
            up = np.clip(strong * habits["keen"][:, :, None] + (1 - strong) * bluffs,
                         RARELY, 1 - RARELY)
        fold = np.zeros_like(up)
        if spot not in FREE:
            folds = how_often(FOLDS, "folds", LIMPER_FOLDS * limped + scared)
            if spot == BLIND:
                folds = folds * (1 - raises)
            # Hands that would fold are sometimes raised as a bluff instead.
            random = habits["random"][:, :, 0]
            needed = np.clip((folds / (1 - up[:, :, 0]) - random / 2) / (1 - random), 0, 1)
            folding = habits["random"] / 2 + (1 - habits["random"]) * (1 - above(needed))
            fold = np.clip(folding, RARELY, 1 - RARELY) * (1 - up)
        table = np.empty((3, *up.shape), dtype=np.float32)
        table[FOLD_], table[PASSIVE_], table[RAISE_] = fold, 1 - fold - up, up
        return table

    def near_rates(self, situation: str) -> np.ndarray:
        """How often each sample of the baseline type folds, plays passively and raises."""
        usual = self.prior.rates(situation)
        folds, raises = self._leaks[spot_of(situation)].T
        rates = usual * np.stack([folds, np.ones(LEAKS), raises], axis=1)
        return rates / rates.sum(axis=1, keepdims=True)


@lru_cache(maxsize=4)
def player_types(prior) -> PlayerTypes:
    """One set for each baseline."""
    return PlayerTypes(prior)
