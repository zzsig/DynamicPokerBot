"""Common types of player, so that the bot can recognize one within a few hands.

A type says how often such players bet, raise, call and fold in each kind of decision, with hands of
each strength, and how large they bet with them. People of one type still differ, so a type stands
for `SAMPLES` different sets of habits in every spot. One further type plays close to the baseline,
perhaps with a leak.

`type_model.TypeModel` learns which type an opponent is and, within it, which habits they have.

`people.npz` holds the types. They were fitted to 330,328 two-player hands of 3,843 real people in
2009, as ADAPTIVE.md describes. Source of the hands: Juho Kim, A Dataset of Poker Hand Histories,
doi 10.5281/zenodo.24632964, CC BY 4.0. No test opponent of `scripted`, `practice` or `weak` was
used. `near` holds tables of the same form for the last type. Each was fitted to the play of one of
the four strong strategies named in `strong`, with 100 big blinds, half against itself and half
against casual players.
"""

from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np

from pokerbot.game.boards import board_table
from pokerbot.game.cards import COMBOS, RANKS
from pokerbot.game.public import PASSIVE_, RAISE_, PublicState

FILE = Path(__file__).with_name("people.npz")
NEAR_BASELINE = "plays close to the standard strategy"
# The spots in which a player's habits are taken to be unrelated, apart from what the type says.
BLIND, LIMPED, RAISED, RERAISED = "blind", "limped", "raised", "reraised"  # before the flop
# Free to check: after raising last, to someone who raised last, and otherwise.
LEADS, KEEPS_ON, INTO, STABS = "leads", "keeps on", "into", "stabs"
BET, BET_AGAIN = "bet", "bet again"  # facing a bet, or a raise, after the flop
SPOTS = (BLIND, LIMPED, RAISED, RERAISED, LEADS, KEEPS_ON, INTO, STABS, BET, BET_AGAIN)
SAMPLES = 120  # sets of habits for each type in each spot
# How much people of one type differ, in log odds: in how often they raise, how often they fold, and
# how much more often they raise their best hands than their worst. See `_heavy_steps`.
SPREAD = {"raises": 0.6, "folds": 0.75, "honest": 0.5}
STEPS = 40  # strengths, from 0 to 1, are rounded to this many steps
_MIDDLE = (np.arange(STEPS) + 0.5) / STEPS
# Before the flop people like some hands better than their strength says. This is added to the log
# odds of beating another hand: for two of a suit, for neighbours (less with each rank between), and
# for a pair.
SUITED, CONNECTED, PAIRED = 1.0, 2.0, 1.5
SIZE_CUTS = (0.42, 0.7, 1.15)  # between the four sizes of bets, as a share of the pot
RARELY = 0.004  # nobody is certain to take or avoid a legal action
LEAKS = 60  # sets of habits in each spot for players near the baseline, for each strong strategy


def _tastes() -> np.ndarray:
    """Factors on how often a player bets each of the four sizes, whatever they hold.

    No taste, four strong and four mild ones for a single size, and six for two sizes.
    """
    one = [np.where(np.arange(4) == size, 1, factor) for factor in (0.03, 0.2) for size in range(4)]
    two = [np.where(np.isin(np.arange(4), pair), 1, 0.05) for pair in combinations(range(4), 2)]
    return np.array([np.ones(4), *one, *two])


# A player may bet some sizes more than others of their type do. A taste is learned for each spot,
# and only what it does not explain says something about the type. Real people have mild tastes. A
# strong player may well use a single size, because their strategy was worked out for that one.
TASTES = _tastes()
MILD = slice(5, 9)
NO_TASTE, STRONG_NO_TASTE = 0.7, 0.3  # the starting chance that a person, or a strong player, has none


def taste_chances(people: int) -> np.ndarray:
    """The starting chance of each taste for so many types of people, and in the last row for a
    strong player."""
    chances = np.zeros((people + 1, len(TASTES)))
    chances[:-1, MILD] = (1 - NO_TASTE) / len(TASTES[MILD])
    chances[-1] = (1 - STRONG_NO_TASTE) / (len(TASTES) - 1)
    chances[:, 0] = [NO_TASTE] * people + [STRONG_NO_TASTE]
    return chances


def kind_of(state: PublicState, seat: int) -> tuple[str, float]:
    """The kind of decision `seat` faces, and the size of the bet to call, on a scale of its own.

    It tells more kinds apart than `PublicState.situation`. The size is 0 for a bet of the pot, 1
    more for twice as much, and kept within 2 steps of that.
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
        named = {"pre blind": BLIND, "pre limped": LIMPED, "pre reraised": RERAISED}
        return named.get(kind, RAISED)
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

    It is Student's t with two degrees of freedom. A few people do have habits far from everyone
    else's, such as calling nearly every bet, and the bot can only learn what it thinks possible.
    """
    share = (np.arange(count) + 0.5) / count
    return (2 * share - 1) / np.sqrt(2 * share * (1 - share))


def _blend(known: np.ndarray, at) -> np.ndarray:
    """How much each `known` place (first axis) counts at the places `at`, with straight lines in
    between."""
    return np.array([np.interp(at, known, row) for row in np.eye(len(known))])


def _shares(odds: np.ndarray) -> np.ndarray:
    """Odds along the last axis as chances that add up to 1."""
    return odds / odds.sum(-1, keepdims=True)


class PlayerTypes:
    """The habits that each type may have. They never change, so all opponents share them.

    The file has log odds of each action by knot of strength, in blocks. Each kind of decision has
    one block, or one for each size of the bet to call. Between two sizes or two knots, both count.
    """

    def __init__(self, prior):
        self.prior = prior
        saved = np.load(FILE)
        # Type (or strong strategy, in `_near`), block, knot of strength, action.
        self._logits, self._near = saved["logits"].astype(float), saved["near"].astype(float)
        self.common = saved["shares"].astype(float)  # how common each type is
        self.strategies = len(self._near)
        self._knots, self._sizes = saved["knots"], saved["sizes"]
        self._blocks = {}  # for each kind of decision: the first of its blocks, and how many it has
        place = 0
        for kind, blocks in zip(saved["kinds"].tolist(), saved["blocks"].tolist()):
            self._blocks[kind] = place, blocks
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
        # half of the samples have none. An unknown strong player may play like one of the
        # strategies in one spot and like another in the next, so every strategy comes with every
        # leak.
        leaks = np.exp(rng.normal(0, 0.8, (len(SPOTS), LEAKS, 2)))
        leaks[:, :LEAKS // 2] = 1
        self._leaks = dict(zip(SPOTS, np.tile(leaks, (1, len(self._near), 1))))
        self._tables, self._bets = {}, {}

    def __deepcopy__(self, memo):
        return self

    def _usual(self, tables: np.ndarray, kind: str, size: float) -> np.ndarray:
        """Log odds of folding, passive play and the four sizes of raises, by table and strength."""
        first, blocks = self._blocks[kind]
        logits = tables[:, first:first + blocks]  # table, block, knot, action
        logits = (np.einsum("b,tbka->tka", _blend(self._sizes, size), logits) if blocks > 1
                  else logits[:, 0])
        return np.einsum("ks,tka->tsa", _blend(self._knots, _MIDDLE), logits)

    def rules(self, kind: str, size: float, can_raise: bool = True) -> np.ndarray:
        """The three chances (first axis) for each type, sample and step of strength.

        The baseline type is left out: see `near_rules`.
        """
        key = kind, size, can_raise
        if key not in self._tables:
            habits = self._habits[spot_of(kind)]
            folds, raises, honest = (habits[name][:, :, None]
                                     for name in ("folds", "raises", "honest"))
            self._tables[key] = self._table(self._logits, kind, size, can_raise, folds,
                                            raises + honest * (2 * _MIDDLE - 1))
        return self._tables[key]

    def near_rules(self, kind: str, size: float, can_raise: bool = True) -> np.ndarray:
        """The three chances (first axis) for each sample and step of strength of the baseline type.

        The samples are all leaks of the first strong strategy, then those of the next.
        """
        key = NEAR_BASELINE, kind, size, can_raise
        if key not in self._tables:
            folds, raises = np.log(self._leaks[spot_of(kind)][:LEAKS]).T[:, None, :, None]
            rules = self._table(self._near, kind, size, can_raise, folds, raises)
            self._tables[key] = rules.reshape(3, -1, STEPS)
        return self._tables[key]

    def strong_rules(self, kind: str, size: float, can_raise: bool = True) -> np.ndarray:
        """The three chances (first axis) for each strong strategy, without a leak, and step of
        strength."""
        key = "strong", kind, size, can_raise
        if key not in self._tables:
            none = np.zeros((1, 1, 1))
            self._tables[key] = self._table(self._near, kind, size, can_raise, none, none)[:, :, 0]
        return self._tables[key]

    def _table(self, tables, kind, size, can_raise, folds, raises) -> np.ndarray:
        """The chances of folding, passive play and raising (first axis), by table, sample and step
        of strength.

        `folds` and `raises` say how much higher the log odds of those are than usual.
        """
        usual = np.exp(self._usual(tables, kind, size))[:, None]
        raising = usual[..., 2:].sum(-1) * np.exp(raises)
        folding = np.broadcast_to(usual[..., 0] * np.exp(folds), raising.shape)
        table = np.stack([folding, np.broadcast_to(usual[..., 1], raising.shape), raising])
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
            people, strong = (np.exp(self._usual(tables, kind, size)[..., 2:])
                              for tables in (self._logits, self._near))
            average = np.einsum("t,tsa->sa", self.common, people)
            # Strong players differ in the sizes that they like, so half of it is what people do.
            near = (_shares(average) + _shares(strong).mean(axis=0)) / 2
            chances = np.concatenate([_shares(people), near[None]])
            self._bets[key] = 0.95 * chances + 0.05 / chances.shape[-1]
        return self._bets[key]

    def sizes_by_taste(self, kind: str, size: float) -> np.ndarray:
        """As `bet_sizes`, for each of `TASTES` along a new second axis."""
        key = "tastes", kind, size
        if key not in self._bets:
            liked = self.bet_sizes(kind, size)[:, None] * TASTES[:, None]
            liked /= liked.sum(axis=-1, keepdims=True)
            self._bets[key] = 0.98 * liked + 0.02 / liked.shape[-1]
        return self._bets[key]

    def near_rates(self, kind: str, situation: str) -> np.ndarray:
        """How often each sample of the baseline type folds, plays passively and raises."""
        usual = self.prior.rates(situation)
        folds, raises = self._leaks[spot_of(kind)].T
        rates = usual * np.stack([folds, np.ones(len(folds)), raises], axis=1)
        return rates / rates.sum(axis=1, keepdims=True)


@lru_cache(maxsize=4)
def player_types(prior) -> PlayerTypes:
    """One set for each baseline."""
    return PlayerTypes(prior)
