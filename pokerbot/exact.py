"""Score a strategy we trained ourselves without playing hands.

Playing hands one by one is slow, because the luck of the cards hides the result. Here every
pair of starting hands and every line of betting is worked out at once, weighted by how often it
happens. Only the board cards are sampled. The method is the public tree walk of Johanson and
others (2011, https://www.ijcai.org/Proceedings/11/Papers/054.pdf).

    python -m pokerbot.exact FOLDER --against OTHER_FOLDER
    python -m pokerbot.exact FOLDER --against always-calls
    python -m pokerbot.exact FOLDER --worst-case turn

The first two give what the strategy wins. Each round goes through all 1,755 different flops with
one random turn and river card each. The third gives what a perfect opponent wins. That opponent
plays the strategy itself until the given street and then the best answer to it, on random flops
with all turn and river cards. From before the flop it needs all flops, which can take hours.

There are two limits. Bets can only have the sizes that were trained, so both strategies need the
same betting tree, and a perfect opponent could win more with other sizes. And it only works for
strategies that never change, so not for the adapting bot or for solving during play.
"""

import argparse
import ctypes
import importlib.util
import json
import math
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path
from random import Random

import numpy as np

from pokerbot.cards import DECK
from pokerbot.cli import check_folder, commit
from pokerbot.opponents import strength
from pokerbot.strategy import CALL_MARGIN, RAISE_STRENGTH
from pokerbot.table import BIG_BLIND, SMALL_BLIND, STREETS
from pokerbot.trained import (
    RIVER_GROUPS, SUIT_ORDERS, TREE, TrainedStrategy, _board_numbers, _flops, _rename,
    hand_number,
)

ALWAYS_CALLS = "always-calls"
HANDS = 1326
# The two cards of each hand, in the order of `hand_number`.
HIGH, LOW = np.array([(high, low) for high in range(52) for low in range(high)]).T
# Ways to deal the other player's hand, and then the cards of each street.
OTHER_HANDS = math.comb(50, 2)
FLOPS_LEFT, TURNS_LEFT, RIVERS_LEFT = math.comb(48, 3), 45, 44


# The numeric part is in C.

ACTS, FOLDED, SHOWDOWN = range(3)
TOO_SMALL, NO_GROUP = -1, 0  # how `exact_flop` can end without a result
# Must match `Row` in _exact.c.
ROW = np.dtype([(name, "<i8") for name in (
    "kind", "street", "player", "child", "count", "slot", "amount", "raise")]
    + [("call_from", "<f8")])

_pointer, _whole = ctypes.c_void_p, ctypes.c_int64


class _Job(ctypes.Structure):
    """Must match `Job` in _exact.c."""

    _fields_ = [
        ("rows", _pointer), ("row_count", _whole), ("me", _whole), ("best_from", _whole),
        ("raise_from", ctypes.c_double), ("shares", _pointer * 4 * 2), ("groups", _whole * 4),
        ("starts", _pointer), ("start_count", _whole), ("flop", _pointer),
        ("flop_suits", _pointer), ("flop_suit_count", _whole), ("turn_count", _whole),
        ("turns", _pointer), ("turn_groups", _pointer), ("turn_suits", _pointer),
        ("turn_suit_starts", _pointer), ("turn_weights", _pointer), ("rivers", _pointer),
        ("river_starts", _pointer), ("river_weights", _pointer), ("river_groups", _pointer),
    ]


def open_library(path: str | None, size: str, job) -> ctypes.CDLL | None:
    """A compiled C part, or None if it is missing or its function `size` tells that it was built
    for another layout of `job`."""
    if path is None:
        return None
    library = ctypes.CDLL(path)
    function = getattr(library, size, None)
    if function is None:
        return None
    function.restype = _whole
    return library if function() == ctypes.sizeof(job) else None


def find_part(name: str) -> str | None:
    found = importlib.util.find_spec(name)
    return found.origin if found else None


def load_library(path: str | None) -> ctypes.CDLL | None:
    library = open_library(path, "exact_job_size", _Job)
    if library is None:
        return None
    table = np.ctypeslib.ndpointer(np.float32, ndim=2, flags="C_CONTIGUOUS")
    numbers = np.ctypeslib.ndpointer(np.int64, flags="C_CONTIGUOUS")
    library.exact_spots.argtypes = [np.ctypeslib.ndpointer(ROW), _whole, numbers, _whole, numbers]
    library.exact_spots.restype = _whole
    library.exact_space.argtypes = [_whole]
    library.exact_space.restype = _whole
    library.exact_flop.argtypes = [ctypes.POINTER(_Job), table, table, _whole, _pointer]
    library.exact_shares.argtypes = [np.ctypeslib.ndpointer("<i4"), _whole, numbers, numbers,
                                     _whole, numbers, _whole, table]
    library.exact_hand_value.argtypes = [numbers, _whole]
    return library


_library = load_library(find_part("pokerbot._exact"))
_kept = threading.local()


def _working_space(size: int) -> int:
    """Memory for the C part. Each thread keeps its own, because asking for new memory for every
    flop took as long as the work."""
    if getattr(_kept, "space", None) is None or _kept.space.nbytes < size:
        _kept.space = np.empty(size, dtype=np.uint8)
    return _kept.space.ctypes.data


# Boards.

@dataclass(frozen=True)
class Next:
    """A card that can come, and how many cards it stands for."""

    card: int
    weight: float
    same: tuple  # the suit changes that still leave the board as it is


def next_cards(board, same) -> list[Next]:
    """The cards that can follow, leaving out those that only differ by a suit change."""
    found = []
    for card in range(52):
        if card not in board and card == min(_rename(card, suits) for suits in same):
            left = tuple(suits for suits in same if _rename(card, suits) == card)
            found.append(Next(card, len(same) / len(left), left))
    return found


def flop_weight(flop: int) -> int:
    """How many real flops this one stands for."""
    return len(SUIT_ORDERS) // len(_flops()[flop][1])


def hand_numbers(board) -> tuple[np.ndarray, np.ndarray]:
    """Which hands avoid the board, and their positions among those, as in `hand_number`."""
    cards = np.array(board)[:, None]
    possible = ((cards != HIGH) & (cards != LOW)).all(axis=0)
    high = HIGH[possible] - (cards < HIGH[possible]).sum(axis=0)
    low = LOW[possible] - (cards < LOW[possible]).sum(axis=0)
    return possible, high * (high - 1) // 2 + low


# Betting.

class Tree:
    """The trained betting situations as a table, with the actions of each one side by side."""

    def __init__(self, root):
        if _library is None:
            raise RuntimeError("The C part of pokerbot is missing. Install a C compiler, then run "
                               "`pip install -e .` again")
        nodes, put_in, folder = [root], [(BIG_BLIND // SMALL_BLIND, 1)], [None]
        rows = []
        for i, node in enumerate(nodes):  # `nodes` grows on the way
            street = STREETS.index(node.street)
            if not node.branches:
                lost = put_in[i][folder[i]] if folder[i] is not None else node.level
                kind = SHOWDOWN if folder[i] is None else FOLDED
                rows.append((kind, street, folder[i] or 0, 0, 0, 0, lost, -1, 0.0))
                continue
            rows.append((ACTS, street, node.player, len(nodes), len(node.branches), node.start, 0,
                         *self._rule(node, put_in[i])))
            for number, branch in enumerate(node.branches):
                folds = node.is_fold and number == node.is_call
                paid = list(put_in[i])
                if not folds:
                    paid[node.player] = node.level if number == 0 else branch.level
                nodes.append(branch)
                put_in.append(tuple(paid))
                folder.append(node.player if folds else None)
        self.nodes = nodes
        self.rows = np.array(rows, dtype=ROW)
        before = self.rows[(self.rows["kind"] == ACTS) & (self.rows["street"] == 0)]
        children = np.concatenate([np.arange(row["child"], row["child"] + row["count"])
                                   for row in before])
        begins = (self.rows["kind"] == ACTS) & (self.rows["street"] == 1)
        self.starts = children[begins[children]].astype(np.int64)
        # The situations with a choice, and how many actions they have in all.
        self.choices = {(player, street): [
            node for node in nodes if len(node.branches) > 1 and node.player == player
            and node.street == name] for player in range(2) for street, name in enumerate(STREETS)}
        self.widths = {key: sum(len(node.branches) for node in choices)
                       for key, choices in self.choices.items()}
        self.spots = _library.exact_spots(self.rows, len(self.rows), self.starts, len(self.starts),
                                          np.empty(len(self.rows), dtype=np.int64))

    @staticmethod
    def _rule(node, put_in) -> tuple[int, float]:
        """`rule_action` for this situation: which raise strong hands make, or -1, and how strong
        the others must be to call. The trainer's counting in small blinds makes no difference."""
        pot, level = sum(put_in), max(put_in)
        to_call = level - put_in[node.player]
        best = -1
        if node.raises:
            sizes = [branch.level for branch in node.raises]
            best = min(range(len(sizes)), key=lambda i: abs(sizes[i] - (level + pot + to_call)))
            best += node.is_call + node.is_fold
        return best, CALL_MARGIN * (to_call / (pot + to_call)) if to_call else -math.inf


class Shares:
    """The chance of each action for each group of cards, or -1 where training never came."""

    def __init__(self, strategy: TrainedStrategy, tree: Tree):
        self._strategy, self._tree = strategy, tree
        self.preflop = [self._table(player, 0, strategy._groups[0]) for player in range(2)]
        self.late = [{street: self._table(player, street) for street in (2, 3)}
                     for player in range(2)]

    def flop(self, player: int, flop: int) -> np.ndarray:
        """The same for one flop, by hand number."""
        possible, numbers = hand_numbers(_flops()[flop][0])
        groups = self._strategy._groups[1][flop * math.comb(49, 2) + numbers]
        shares = np.zeros((self._tree.widths[player, 1], HANDS), dtype=np.float32)
        shares[:, possible] = self._table(player, 1, groups)
        return shares

    def _table(self, player: int, street: int, groups=None) -> np.ndarray:
        choices, name = self._tree.choices[player, street], STREETS[street]
        hands = self._strategy._hands[name]
        groups = np.arange(hands) if groups is None else groups.astype(np.int64)
        table = np.empty((self._tree.widths[player, street], len(groups)), dtype=np.float32)
        if choices and not _library.exact_shares(
                self._strategy._sums[name, player], hands,
                np.array([node.start for node in choices]),
                np.array([len(node.branches) for node in choices]), len(choices),
                groups, len(groups), table):
            raise ValueError("A training total is too large for the trainer's file format")
        return table


class AlwaysCalls:
    """Stands in for `Shares`: a player who only checks and calls."""

    def __init__(self, shares: Shares, tree: Tree):
        self._tree = tree
        self.preflop = [self._first_only(player, 0, HANDS) for player in range(2)]
        self.late = [{street: self._first_only(player, street, table.shape[1])
                      for street, table in shares.late[player].items()} for player in range(2)]

    def flop(self, player: int, flop: int) -> np.ndarray:
        return self._first_only(player, 1, HANDS)

    def _first_only(self, player: int, street: int, columns: int) -> np.ndarray:
        table = np.zeros((self._tree.widths[player, street], columns), dtype=np.float32)
        table[[node.start for node in self._tree.choices[player, street]]] = 1
        return table


# One flop.

class Board:
    """A flop and the cards that can follow it: all of them, or one random turn and river."""

    def __init__(self, strategy: TrainedStrategy, flop: int, rng: Random | None = None):
        def pick(cards):
            if rng is None:
                return cards
            weights = [card.weight for card in cards]
            return [replace(rng.choices(cards, weights)[0], weight=sum(weights))]

        cards, same = _flops()[flop]
        turns = pick(next_cards(cards, same))
        rivers = [pick(next_cards((*cards, turn.card), turn.same)) for turn in turns]
        groups = np.zeros((len(turns), HANDS), dtype=np.int64)
        for row, turn in zip(groups, turns):
            possible, numbers = hand_numbers((*cards, turn.card))
            board = _board_numbers("turn")[*cards, turn.card]
            row[possible] = strategy._groups[2][board * math.comb(48, 2) + numbers]
        every_river = [river for after in rivers for river in after]

        def whole(values):
            return np.array(values, dtype=np.int64)

        self.arrays = {
            "flop": whole(cards), "flop_suits": whole(same), "turn_groups": groups,
            "turns": whole([turn.card for turn in turns]),
            # A hand that ends early counts once, so later ones must be averages over the cards.
            "turn_weights": np.array([turn.weight for turn in turns]) / TURNS_LEFT,
            "turn_suits": whole([suits for turn in turns for suits in turn.same]),
            "turn_suit_starts": np.cumsum(whole([0] + [len(turn.same) for turn in turns])),
            "rivers": whole([river.card for river in every_river]),
            "river_starts": np.cumsum(whole([0] + [len(after) for after in rivers])),
            "river_weights": np.array([river.weight for river in every_river]) / RIVERS_LEFT,
            "river_groups": strategy._river_groups.astype(np.int64),
        }
        self.counts = {"flop_suit_count": len(same), "turn_count": len(turns)}


def value_flop(tree: Tree, board: Board, me: int, best_from: int, tables, reach) -> np.ndarray:
    """What each hand of player `me` wins at each of the tree's `starts`, in small blinds.

    `tables` has {street: shares} for each player, and `reach` the chance that the other player
    gets there with each hand. The values are added up over all hands of the other player, and
    are averages over the cards to come.
    """
    arrays = {"rows": tree.rows, "starts": tree.starts, **board.arrays}
    job = _Job(me=me, best_from=best_from, raise_from=RAISE_STRENGTH,
               row_count=len(tree.rows), start_count=len(tree.starts), **board.counts,
               **{name: array.ctypes.data for name, array in arrays.items()})
    for player in range(2):
        for street, table in tables[player].items():
            job.shares[player][street] = table.ctypes.data
            job.groups[street] = table.shape[1]
    values = np.empty((len(tree.starts), HANDS), dtype=np.float32)
    result = _library.exact_flop(ctypes.byref(job), reach, values, tree.spots,
                                 _working_space(_library.exact_space(tree.spots)))
    if result == TOO_SMALL:
        raise RuntimeError("The betting tree needs more memory than was worked out for it")
    if result == NO_GROUP:
        raise ValueError(f"{RIVER_GROUPS} has no group for a hand on {board.arrays['flop']}")
    return values


# Before the flop.

@lru_cache(maxsize=1)
def _strengths() -> np.ndarray:
    return np.array([strength((DECK[high], DECK[low]), ()) for high, low in zip(HIGH, LOW)])


@lru_cache(maxsize=1)
def _suit_changes() -> np.ndarray:
    """For each suit change, the number that each hand gets."""
    return np.array([[hand_number((_rename(high, suits), _rename(low, suits)))
                      for high, low in zip(HIGH, LOW)] for suits in SUIT_ORDERS])


def average_all_suits(values: np.ndarray) -> np.ndarray:
    """`values` has a number for each hand in its last axis. Average it over all suit changes."""
    return values[..., _suit_changes()].mean(axis=-2)


def _against(reach: np.ndarray) -> np.ndarray:
    """The total `reach` of the hands that share no card with each hand."""
    by_card = np.bincount(HIGH, reach, 52) + np.bincount(LOW, reach, 52)
    return reach.sum() - by_card[HIGH] - by_card[LOW] + reach


def _chance(tree: Tree, row, action: int, shares) -> np.ndarray:
    """How often each hand takes this action before the flop."""
    if row["count"] == 1:
        return np.ones(HANDS)
    chance = shares.preflop[row["player"]][row["slot"] + action].astype(np.float64)
    calls = np.where(_strengths() >= row["call_from"], 0, 1)
    rule = np.where((row["raise"] >= 0) & (_strengths() >= RAISE_STRENGTH), row["raise"], calls)
    return np.where(chance < 0, rule == action, chance)


def _fold_amount(row, me: int) -> int:
    return -row["amount"] if row["player"] == me else row["amount"]


def before_flop(tree: Tree, me: int, mine, theirs) -> tuple[np.ndarray, np.ndarray, float]:
    """How likely each of my hands and of theirs is to get to each of the tree's `starts`, and
    what folds before the flop win me, added up over all pairs of hands."""
    own, reach = (np.zeros((len(tree.starts), HANDS), dtype=np.float32) for _ in range(2))
    place = {row: i for i, row in enumerate(tree.starts)}
    folds = 0.0
    waiting = [(0, np.ones(HANDS), np.ones(HANDS))]
    while waiting:
        number, my_chance, their_chance = waiting.pop()
        row = tree.rows[number]
        if row["kind"] == FOLDED:
            folds += _fold_amount(row, me) * float(my_chance @ _against(their_chance))
        elif number in place:
            own[place[number]], reach[place[number]] = my_chance, their_chance
        else:
            for action in range(row["count"]):
                child = int(row["child"]) + action
                if row["player"] == me:
                    chance = _chance(tree, row, action, mine)
                    waiting.append((child, my_chance * chance, their_chance))
                else:
                    chance = _chance(tree, row, action, theirs)
                    waiting.append((child, my_chance, their_chance * chance))
    return own, reach, folds


def best_before_flop(tree: Tree, me: int, theirs, later: np.ndarray) -> float:
    """What the best play before the flop wins, added up over all pairs of hands, if `later` has
    what each hand wins from each of the tree's `starts`."""
    place = {row: i for i, row in enumerate(tree.starts)}

    def value(number: int, reach: np.ndarray) -> np.ndarray:
        row = tree.rows[number]
        if row["kind"] == FOLDED:
            return _fold_amount(row, me) * _against(reach)
        if number in place:
            return later[place[number]]
        mine = row["player"] == me
        values = [value(int(row["child"]) + action,
                        reach if mine else reach * _chance(tree, row, action, theirs))
                  for action in range(row["count"])]
        return np.max(values, axis=0) if mine else np.sum(values, axis=0)

    return float(value(0, np.ones(HANDS)).sum())


# Results.

@dataclass(frozen=True)
class Score:
    """Winnings in big blinds per 100 hands, with the half-width of the 95% range."""

    rate: float
    margin: float
    with_button: float
    without_button: float

    def __str__(self):
        return (f"{self.rate:+.2f} ± {self.margin:.2f} bb/100 ({self.with_button:+.2f} with the "
                f"button, {self.without_button:+.2f} without)")


def _score(seats, margin: float) -> Score:
    scale = 100 * SMALL_BLIND / BIG_BLIND
    without_button, with_button = (float(seat) * scale for seat in seats)
    return Score((with_button + without_button) / 2, margin * scale, with_button, without_button)


def students_t(freedom: int) -> float:
    """How many standard errors a 95% range reaches when the spread itself is an estimate from
    few numbers. With x = sqrt(freedom) * tan(angle), its density is a power of the cosine."""
    angles = np.linspace(0, math.pi / 2, 200_001)
    area = np.cumsum(np.cos(angles) ** (freedom - 1))
    return math.sqrt(freedom) * math.tan(np.interp(0.95 * area[-1], area, angles))


PAIRS = HANDS * OTHER_HANDS
DEALS = PAIRS * FLOPS_LEFT


def versus(strategy: TrainedStrategy, other: TrainedStrategy | str, rounds: int = 4,
           seed: int = 1, workers: int = 1) -> tuple[Score, np.ndarray]:
    """What `strategy` wins against `other`, which can be ALWAYS_CALLS.

    Also returns the part that each flop adds in each round and seat, in small blinds a hand.
    """
    if rounds < 2:
        raise ValueError("At least two rounds are needed to know how exact the result is")
    tree = Tree(strategy.root)
    mine = Shares(strategy, tree)
    if other == ALWAYS_CALLS:
        theirs = AlwaysCalls(mine, tree)
    else:
        check_same_game(strategy, other)
        theirs = Shares(other, tree)
    before = [before_flop(tree, me, mine, theirs) for me in range(2)]

    def play(flop: int) -> list[list[float]]:
        by_player = [[{1: shares.flop(player, flop), **shares.late[player]}
                      for shares in (mine, theirs)] for player in range(2)]
        parts = []
        for round_ in range(rounds):
            board = Board(strategy, flop, Random(f"exact-{seed}-{round_}-{flop}"))
            parts.append([])
            for me, (own, reach, _) in enumerate(before):
                tables = [by_player[player][player != me] for player in range(2)]
                values = value_flop(tree, board, me, len(STREETS), tables, reach)
                parts[-1].append(flop_weight(flop) / DEALS * float((own * values).sum()))
        return parts

    with ThreadPoolExecutor(workers) as pool:
        parts = np.array(list(pool.map(play, range(len(_flops())))))
    seats = [folds / PAIRS + part for (_, _, folds), part in zip(before, parts.mean(axis=1).sum(0))]
    spread = parts.mean(axis=2).var(axis=1, ddof=1).sum()
    return _score(seats, 1.96 * math.sqrt(spread / rounds)), parts


def worst_case(strategy: TrainedStrategy, street: str, flops: int = 12, seed: int = 1,
               workers: int = 1, report=lambda done, total: None) -> tuple[Score, np.ndarray]:
    """What an opponent wins who plays the strategy itself until `street` and perfectly after.

    Before the flop, a perfect opponent would fit its play to the flops in the sample. So from
    there this always takes all of them, and `flops` and `seed` do not matter. Also returns what
    each flop adds in each seat, in small blinds a hand. `report` is called after each flop.
    """
    tree = Tree(strategy.root)
    shares = Shares(strategy, tree)
    best_from = STREETS.index(street)
    before = [before_flop(tree, me, shares, shares) for me in range(2)]
    weights = [flop_weight(flop) for flop in range(len(_flops()))]
    if best_from:
        if flops < 2:
            raise ValueError("At least two flops are needed to know how exact the result is")
        picked = Random(f"exact-{seed}").choices(range(len(weights)), weights, k=flops)
        weights = [sum(weights) / flops] * len(weights)
    else:
        picked = range(len(weights))

    def play(flop: int):
        board = Board(strategy, flop)
        tables = [{1: shares.flop(player, flop), **shares.late[player]} for player in range(2)]
        return flop, [weights[flop] * value_flop(tree, board, me, best_from, tables, reach)
                      for me, (_, reach, _) in enumerate(before)]

    parts, later = [], np.zeros((2, len(tree.starts), HANDS))
    with ThreadPoolExecutor(workers) as pool:
        for _, both in pool.map(play, picked):
            parts.append([float((own * values).sum()) / DEALS
                          for (own, _, _), values in zip(before, both)])
            if not best_from:
                later += average_all_suits(np.array(both))
            report(len(parts), len(picked))
    parts = np.array(parts)
    if best_from:
        seats = [folds / PAIRS + part for (_, _, folds), part in zip(before, parts.sum(axis=0))]
        spread = parts.mean(axis=1).var(ddof=1) * flops
        return _score(seats, students_t(flops - 1) * math.sqrt(spread)), parts
    later /= FLOPS_LEFT
    return _score([best_before_flop(tree, me, shares, later[me]) / PAIRS for me in range(2)],
                  0.0), parts


def check_same_game(strategy: TrainedStrategy, other: TrainedStrategy) -> None:
    """Both strategies are walked together, so they need the same bets and card groups."""
    if (strategy.folder / TREE).read_bytes() != (other.folder / TREE).read_bytes():
        raise ValueError("The two strategies were trained with different bets")
    ours, others = ([*one._groups, one._river_groups] for one in (strategy, other))
    if not all(map(np.array_equal, ours, others)):
        raise ValueError("The two strategies have different card groups")


def progress():
    """A `report` that says about once a minute how long the rest will take."""
    begin = shown = time.monotonic()

    def report(done: int, total: int) -> None:
        nonlocal shown
        now = time.monotonic()
        if done < total and now - shown >= 60:
            shown = now
            minutes = (now - begin) / done * (total - done) / 60
            left = f"{minutes / 60:.1f} hours" if minutes > 90 else f"{minutes:.0f} minutes"
            print(f"{done:,} of {total:,} flops done, about {left} left", file=sys.stderr)

    return report


def main():
    parser = argparse.ArgumentParser(
        prog="pokerbot.exact", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, help="a strategy prepared with pokerbot.trained")
    question = parser.add_mutually_exclusive_group(required=True)
    question.add_argument("--against", metavar="FOLDER",
                          help=f"what it wins against another strategy, or {ALWAYS_CALLS}")
    question.add_argument("--worst-case", choices=STREETS, metavar="STREET",
                          help="what an opponent wins who plays perfectly from this street on")
    parser.add_argument("--rounds", type=int, default=4,
                        help="with --against: turn and river cards tried on each flop")
    parser.add_argument("--flops", type=int, default=12,
                        help="with --worst-case: random flops; from preflop it uses all 1,755")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--save", type=Path, metavar="FOLDER",
                        help="also save the raw results as JSON")
    args = parser.parse_args()
    if min(args.rounds, args.flops) < 2:
        parser.error("--rounds and --flops must be at least 2")
    if args.save:
        check_folder(args.save)
    strategy = TrainedStrategy(args.folder)
    name = args.folder.resolve().name
    record = {"strategy": name, "seed": args.seed, "commit": commit()}
    if args.worst_case:
        if args.worst_case == STREETS[0]:
            print("This goes through all 1,755 flops and can take hours.", file=sys.stderr)
        score, parts = worst_case(strategy, args.worst_case, args.flops, args.seed, args.workers,
                                  progress())
        label = f"worst-case-{args.worst_case}-{name}"
        print(f"An opponent who plays perfectly from the {args.worst_case} on wins {score}.")
    else:
        other = args.against
        if other != ALWAYS_CALLS:
            other = TrainedStrategy(other)
            record["other_sha256"] = other.checksums()
        score, parts = versus(strategy, other, args.rounds, args.seed, args.workers)
        label = f"exact-{name}-against-{Path(args.against).resolve().name}"
        print(f"{name} wins {score} against {args.against}.")
    if args.save:
        record |= {"name": label, **asdict(score), "strategy_sha256": strategy.checksums(),
                   "small_blinds_by_flop": parts.tolist()}
        (args.save / f"{label}-seed-{args.seed}.json").write_text(json.dumps(record) + "\n")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, RuntimeError, ValueError) as error:  # it says what is wrong
        sys.exit(str(error))
