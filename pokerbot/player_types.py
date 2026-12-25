"""Common types of player, so that the bot can recognize one within a few hands.

A type says how often such players bet, raise, call and fold in each kind of decision, with hands of each
strength, and how large they bet with them. People of one type still differ, so a type stands for `SAMPLES`
different sets of habits in every spot. One further type plays close to the baseline, perhaps with a leak.

`opponent_model.TypeModel` learns which type an opponent is and, within it, which habits they have.

`people.npz` holds the types. They were fitted to 330,328 two-player hands of 3,843 real people in 2009, as
ADAPTIVE.md describes. Source of the hands: Juho Kim, A Dataset of Poker Hand Histories,
doi 10.5281/zenodo.24632964, CC BY 4.0. No test opponent of `opponents`, `practice` or `weak` was used.
The last type, `near`, has the same form, but was fitted to 400,000 hands of the standard strategy
`stack-sizes-v1` with 100 big blinds, half against itself and half against casual players.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np

from pokerbot.boards import board_table
from pokerbot.cards import COMBOS, RANKS
from pokerbot.public import FOLD_, PASSIVE_, RAISE_, PublicState

FILE = Path(__file__).with_name("people.npz")
NEAR_BASELINE = "plays close to the standard strategy"
# The spots in which a player's habits are taken to be unrelated, apart from what the type says.
BLIND, LIMPED, RAISED, RERAISED = "blind", "limped", "raised", "reraised"  # before the flop
# Free to check: after raising last, to someone who raised last, and otherwise.
LEADS, KEEPS_ON, INTO, STABS = "leads", "keeps on", "into", "stabs"
BET, BET_AGAIN = "bet", "bet again"  # facing a bet, or a raise, after the flop
SPOTS = (BLIND, LIMPED, RAISED, RERAISED, LEADS, KEEPS_ON, INTO, STABS, BET, BET_AGAIN)
SAMPLES = 120  # sets of habits for each type in each spot
# How much people of one type differ, in log odds: in how often they raise, how often they fold, and how
# much more often they raise their best hands than their worst. See `_heavy_steps`.
SPREAD = {"raises": 0.6, "folds": 0.75, "honest": 0.5}
STEPS = 40  # strengths, from 0 to 1, are rounded to this many steps
_MIDDLE = (np.arange(STEPS) + 0.5) / STEPS
# Before the flop people like some hands better than their strength says. This is added to the log odds of
# beating another hand: for two of a suit, for neighbours (less with each rank between), and for a pair.
SUITED, CONNECTED, PAIRED = 1.0, 2.0, 1.5
SIZE_CUTS = (0.42, 0.7, 1.15)  # between the four sizes of bets, as a share of the pot
RARELY = 0.004  # nobody is certain to take or avoid a legal action
LEAKS = 60  # sets of habits in each spot for players near the baseline


def kind_of(state: PublicState, seat: int) -> tuple[str, float]:
    """The kind of decision `seat` faces, and the size of the bet to call, on a scale of its own.

    It tells more kinds apart than `PublicState.situation`. The size is 0 for a bet of the pot, 1 more for
    twice as much, and kept within 2 steps of that.
    """
    owed, street = state.to_call(seat), state.street
    if owed:
        pots = owed / (sum(state.paid) - owed)
        size = round(4 * min(max(np.log2(pots), -2.0), 2.0)) / 4
    if street == "preflop":
        if not owed:
            return "pre limped", 0.0
        if not state.raises:
            return "pre blind", 0.0
        if state.raises > 1:
            return "pre reraised", size
        return "pre limp-raised" if seat == state.button else "pre raised", size
    if owed:
        if state.raises > 1:
            return "raised", size
        return f"{street} bet by {'leader' if state.last_raiser == 1 - seat else 'other'}", size
    last = {None: "nobody", seat: "self"}.get(state.last_raiser, "other")
    quiet = " quiet" if state.quiet and last != "nobody" else ""
    return f"{street} free {last} {'second' if seat == state.button else 'first'}{quiet}", 0.0


def spot_of(kind: str) -> str:
    """The spot that a kind of decision belongs to."""
    if kind.startswith("pre "):
        return {"pre blind": BLIND, "pre limped": LIMPED, "pre reraised": RERAISED}.get(kind, RAISED)
    if " free" not in kind:
        return BET_AGAIN if kind == "raised" else BET
    if " self" in kind:
        return LEADS if kind.startswith("flop") else KEEPS_ON
    return INTO if kind.endswith("other first") else STABS


def size_bin(state: PublicState, seat: int, raise_to: int) -> int:
    """Which of the four sizes a bet or raise is."""
    owed = state.to_call(seat)
    pots = (raise_to - max(state.bets)) / (sum(state.paid) + owed)
    return int(np.searchsorted(SIZE_CUTS, pots))


def steps_of(strength: np.ndarray) -> np.ndarray:
    return np.minimum((strength * STEPS).astype(int), STEPS - 1)


@lru_cache(maxsize=1024)
def hand_steps(board: tuple[str, ...]) -> np.ndarray:
    """The step of strength of each hand, as people see it. Impossible hands have step 0."""
    strength = board_table(board).strength
    if board:
        return steps_of(strength)
    liked = np.log(strength / (1 - strength))
    for i, (first, second) in enumerate(COMBOS):
        gap = abs(RANKS.index(first[0]) - RANKS.index(second[0]))
        liked[i] += SUITED * (first[1] == second[1])
        liked[i] += CONNECTED * max(5 - gap, 0) / 4 if gap else PAIRED
    liked = liked.round(9)
    ordered = np.sort(liked)
    return steps_of((np.searchsorted(ordered, liked, "left")
                     + np.searchsorted(ordered, liked, "right")) / 2 / len(liked))


def _heavy_steps(count: int) -> np.ndarray:
    """Even steps through a distribution like the normal one, but with more extreme values.

    It is Student's t with two degrees of freedom. A few people do have habits far from everyone else's,
    such as calling nearly every bet, and the bot can only learn what it thinks possible.
    """
    share = (np.arange(count) + 0.5) / count
    return (2 * share - 1) / np.sqrt(2 * share * (1 - share))


class PlayerTypes:
    """The habits that each type may have. They never change, so all opponents share them."""

    def __init__(self, prior):
        self.prior = prior
        saved = np.load(FILE)
        # Type, block, knot of strength, action. The last type is the one near the baseline.
        self._logits = np.concatenate([saved["logits"], saved["near"][None]]).astype(float)
        self.common = saved["shares"].astype(float)  # how common each type is
        self._knots, self._sizes = saved["knots"], saved["sizes"]
        self._first = {}
        place = 0
        for kind, blocks in zip(saved["kinds"].tolist(), saved["blocks"].tolist()):
            self._first[kind] = place, blocks
            place += blocks
        self.names = [*saved["names"].tolist(), NEAR_BASELINE]
        types = len(self.common)
        rng = np.random.default_rng(1)
        # Even steps in a random order for each type, so that few samples cover the range.
        steps = _heavy_steps(SAMPLES)
        self._habits = {spot: {
            habit: spread * np.stack([rng.permutation(steps) for _ in range(types)])
            for habit, spread in SPREAD.items()} for spot in SPOTS}
        # Leaks are factors on how often they fold and raise, compared with calling. In every spot
        # half of the samples have none.
        leaks = np.exp(rng.normal(0, 0.8, (len(SPOTS), LEAKS, 2)))
        leaks[:, :LEAKS // 2] = 1
        self._leaks = dict(zip(SPOTS, leaks))
        self._tables, self._bets = {}, {}

    def __deepcopy__(self, memo):
        return self

    def _usual(self, kind: str, size: float) -> np.ndarray:
        """Log odds of folding, passive play and the four sizes of raises, by type and strength."""
        first, blocks = self._first[kind]
        logits = self._logits[:, first:first + blocks]
        if blocks > 1:
            at = np.array([np.interp(size, self._sizes, row) for row in np.eye(blocks)])
            logits = np.einsum("b,tbka->tka", at, logits)
        else:
            logits = logits[:, 0]
        between = np.array([np.interp(_MIDDLE, self._knots, row) for row in np.eye(len(self._knots))])
        return np.einsum("ks,tka->tsa", between, logits)

    def rules(self, kind: str, size: float, can_raise: bool = True) -> np.ndarray:
        """The three chances (first axis) for each type, sample and step of strength.

        The baseline type is left out: see `near_rules`.
        """
        key = kind, size, can_raise
        if key not in self._tables:
            habits = self._habits[spot_of(kind)]
            folds, raises, honest = (habits[name][:, :, None] for name in ("folds", "raises", "honest"))
            self._tables[key] = self._table(kind, size, can_raise, slice(-1), folds,
                                            raises + honest * (2 * _MIDDLE - 1))
        return self._tables[key]

    def near_rules(self, kind: str, size: float, can_raise: bool = True) -> np.ndarray:
        """The three chances (first axis) for each leak and step of strength of the baseline type."""
        key = NEAR_BASELINE, kind, size, can_raise
        if key not in self._tables:
            folds, raises = np.log(self._leaks[spot_of(kind)]).T[:, None, :, None]
            self._tables[key] = self._table(kind, size, can_raise, slice(-1, None), folds, raises)[:, 0]
        return self._tables[key]

    def _table(self, kind, size, can_raise, types, folds, raises) -> np.ndarray:
        """`folds` and `raises` say how much higher the log odds of those are than usual."""
        usual = np.exp(self._usual(kind, size)[types])[:, None]
        up = usual[..., 2:].sum(-1) * np.exp(raises)
        fold = np.broadcast_to(usual[..., 0] * np.exp(folds), up.shape)
        table = np.stack([fold, np.broadcast_to(usual[..., 1], up.shape), up])
        table /= table.sum(axis=0)
        if not can_raise:
            table[PASSIVE_] += table[RAISE_]
            table[RAISE_] = 0
        legal = np.array([" free" not in kind and kind != "pre limped", True, can_raise])
        table = np.where(legal[:, None, None, None], np.maximum(table, RARELY), 0)
        return (table / table.sum(axis=0)).astype(np.float32)

    def bet_sizes(self, kind: str, size: float) -> np.ndarray:
        """How likely a bet or raise has each of the four sizes, by type and strength."""
        key = kind, size
        if key not in self._bets:
            chances = np.exp(self._usual(kind, size)[..., 2:])
            people = np.einsum("t,tsa->sa", self.common, chances[:-1])
            chances /= chances.sum(-1, keepdims=True)
            # Other strong players may like other sizes than the baseline does.
            chances[-1] = (chances[-1] + people / people.sum(-1, keepdims=True)) / 2
            self._bets[key] = 0.95 * chances + 0.05 / chances.shape[-1]
        return self._bets[key]

    def near_rates(self, kind: str, situation: str) -> np.ndarray:
        """How often each sample of the baseline type folds, plays passively and raises."""
        usual = self.prior.rates(situation)
        folds, raises = self._leaks[spot_of(kind)].T
        rates = usual * np.stack([folds, np.ones(LEAKS), raises], axis=1)
        return rates / rates.sum(axis=1, keepdims=True)


@lru_cache(maxsize=4)
def player_types(prior) -> PlayerTypes:
    """One set for each baseline."""
    return PlayerTypes(prior)
