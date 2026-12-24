"""Common types of weak player, so that the bot can recognize one within a few hands.

A type says how such players tend to act in each kind of spot: how good a hand they need to go on or to
raise, and how often they bluff. Each type covers a range of players, so it stands for `SAMPLES`
different sets of habits in every spot. One further type plays the baseline, perhaps with a leak.

`opponent_model.TypeModel` learns which type an opponent is and, within it, which habits they have.

The ranges come from what is generally known about weak players. They were not fitted to the test
opponents in `opponents`, `practice` or `weak`.
"""

from functools import lru_cache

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

# For each spot: the lowest and highest hand needed to go on (only when facing a bet), the same to
# bet or raise, and the lowest and highest chance of raising with any other hand. Hands are given by
# strength, the share of possible hands that they beat. Over 1 means never.
TYPES = {
    "calls too much": {
        BLIND: ((0, 0.3), (0.8, 1.05), (0, 0.05)), LIMPED: ((0.85, 1.05), (0, 0.03)),
        RAISED: ((0, 0.35), (0.92, 1.05), (0, 0.02)), RERAISED: ((0.2, 0.75), (0.95, 1.05), (0, 0.02)),
        LEADS: ((0.7, 1), (0, 0.4)), KEEPS_ON: ((0.75, 1), (0, 0.15)), STABS: ((0.75, 1), (0, 0.12)),
        BET: ((0.05, 0.4), (0.88, 1.05), (0, 0.03)), BET_AGAIN: ((0.3, 0.75), (0.93, 1.05), (0, 0.02))},
    "folds too much": {
        BLIND: ((0.3, 0.75), (0.65, 0.95), (0, 0.03)), LIMPED: ((0.8, 1.05), (0, 0.03)),
        RAISED: ((0.5, 0.85), (0.93, 1.02), (0, 0.02)), RERAISED: ((0.8, 0.99), (0.96, 1.02), (0, 0.01)),
        LEADS: ((0.65, 0.95), (0.1, 0.6)), KEEPS_ON: ((0.7, 0.97), (0, 0.2)), STABS: ((0.7, 0.97), (0, 0.1)),
        BET: ((0.45, 0.75), (0.92, 1.02), (0, 0.02)), BET_AGAIN: ((0.75, 0.97), (0.95, 1.02), (0, 0.01))},
    "plays many hands, then gives up": {
        BLIND: ((0, 0.35), (0.5, 0.97), (0, 0.08)), LIMPED: ((0.75, 1.05), (0, 0.05)),
        RAISED: ((0.1, 0.45), (0.9, 1.03), (0, 0.04)), RERAISED: ((0.5, 0.9), (0.95, 1.03), (0, 0.02)),
        LEADS: ((0.6, 0.95), (0.1, 0.6)), KEEPS_ON: ((0.65, 0.97), (0, 0.2)), STABS: ((0.65, 0.97), (0, 0.15)),
        BET: ((0.45, 0.75), (0.88, 1.02), (0, 0.05)), BET_AGAIN: ((0.7, 0.96), (0.93, 1.02), (0, 0.03))},
    "bets once, then gives up": {
        BLIND: ((0, 0.4), (0.2, 0.65), (0, 0.15)), LIMPED: ((0.5, 0.95), (0, 0.15)),
        RAISED: ((0.2, 0.55), (0.8, 0.98), (0, 0.08)), RERAISED: ((0.55, 0.92), (0.93, 1.02), (0, 0.04)),
        LEADS: ((0.45, 0.85), (0.6, 0.98)), KEEPS_ON: ((0.6, 0.95), (0, 0.25)), STABS: ((0.6, 0.92), (0.1, 0.45)),
        BET: ((0.35, 0.65), (0.85, 1.02), (0, 0.08)), BET_AGAIN: ((0.65, 0.95), (0.93, 1.02), (0, 0.04))},
    "bets and bluffs too much": {
        BLIND: ((0, 0.3), (0.1, 0.55), (0, 0.5)), LIMPED: ((0.3, 0.8), (0.05, 0.5)),
        RAISED: ((0.05, 0.45), (0.6, 0.93), (0.02, 0.2)), RERAISED: ((0.2, 0.75), (0.8, 0.98), (0, 0.12)),
        LEADS: ((0.35, 0.75), (0.5, 0.95)), KEEPS_ON: ((0.4, 0.78), (0.3, 0.85)), STABS: ((0.4, 0.78), (0.2, 0.7)),
        BET: ((0.15, 0.55), (0.65, 0.95), (0.04, 0.3)), BET_AGAIN: ((0.4, 0.8), (0.75, 0.98), (0.02, 0.2))},
    "plays few hands, but bets them": {
        BLIND: ((0.2, 0.55), (0.3, 0.7), (0, 0.1)), LIMPED: ((0.6, 0.92), (0, 0.12)),
        RAISED: ((0.35, 0.7), (0.85, 0.98), (0, 0.06)), RERAISED: ((0.7, 0.95), (0.93, 1.01), (0, 0.04)),
        LEADS: ((0.5, 0.85), (0.4, 0.85)), KEEPS_ON: ((0.55, 0.88), (0.15, 0.5)), STABS: ((0.55, 0.88), (0.1, 0.35)),
        BET: ((0.35, 0.6), (0.82, 0.98), (0, 0.1)), BET_AGAIN: ((0.6, 0.92), (0.9, 1.01), (0, 0.05))},
    "is hard to place": {
        spot: ((0.3, 1.05), (0, 0.9)) if spot in FREE else ((0, 0.95), (0.3, 1.05), (0, 0.6))
        for spot in SPOTS},
}
ODD_ONE = "is hard to place"
SAMPLES = 120  # sets of habits for each type in each spot
ODD_SHARE = 0.15  # the share of them that may lie anywhere, for players with one untypical habit
STEPS = 40  # strengths, from 0 to 1, are rounded to this many steps
_MIDDLE = (np.arange(STEPS) + 0.5) / STEPS
USUAL_PRICE = {BLIND: 0.25, RAISED: 0.33, RERAISED: 0.36, BET: 0.25, BET_AGAIN: 0.33}
RARELY = 0.004  # nobody is certain to take or avoid a legal action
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


class PlayerTypes:
    """The habits that each type may have. They never change, so all opponents share them."""

    def __init__(self, prior):
        self.prior = prior
        self.names = [*TYPES, NEAR_BASELINE]
        rng = np.random.default_rng(1)
        odd = round(ODD_SHARE * SAMPLES)

        def spread(low, high, count):
            """Even steps in a random order, so that few samples cover the whole range."""
            return low + (rng.permutation(count) + rng.random(count)) / count * (high - low)

        def anyone(low, high):  # habits that say little about the type
            return np.stack([spread(low, high, SAMPLES) for _ in TYPES])[:, :, None]

        self._habits = {}
        for spot in SPOTS:
            limits = [np.stack([np.concatenate([spread(*own, SAMPLES - odd), spread(*wide, odd)])
                                for own, wide in zip(ranges, TYPES[ODD_ONE][spot])])
                      for ranges in (TYPES[name][spot] for name in TYPES)]
            *go_on, raises, bluffs = np.stack(limits, axis=1)[..., None]
            self._habits[spot] = {
                "goes on": go_on[0] if go_on else None, "raises": raises, "bluffs": bluffs,
                "dearer": anyone(0, 1),  # how much more they need for each step in price
                "fades": anyone(-0.03, 0.08),  # and on the turn, and again on the river
                "random": anyone(0, 0.25),  # how often folding or calling ignores the cards
                "blur": anyone(0.015, 0.1),  # how blurred the limits are
                "keen": anyone(0.5, 1),  # the chance of raising with a good enough hand
            }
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
        key = situation, round(20 * cost) / 20
        if key not in self._tables:
            self._tables[key] = self._rules(*key)
        return self._tables[key]

    def _rules(self, situation, cost):
        spot, street = spot_of(situation), STREETS.index(situation.split()[0])
        habits = self._habits[spot]

        def above(limit):
            return 1 / (1 + np.exp(np.clip((limit - _MIDDLE) / habits["blur"], -50, 50)))

        up = np.zeros((len(TYPES), SAMPLES, STEPS))
        if "all-in" not in situation:
            strong = above(habits["raises"])
            up = np.clip(strong * habits["keen"] + (1 - strong) * habits["bluffs"],
                         RARELY, 1 - RARELY)
        fold = np.zeros_like(up)
        if spot not in FREE:
            needed = (habits["goes on"] + habits["dearer"] * (cost - USUAL_PRICE[spot])
                      + habits["fades"] * max(0, street - 1))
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
