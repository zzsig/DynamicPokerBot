"""Work out a near-equilibrium strategy for the betting on one exact flop.

This does for the flop what `solver` does for the turn and river, by the same method. Whole hands
from the flop on are far too big to solve exactly in a few seconds, so this keeps exactly what
matters most for the flop and simplifies what comes later:

- On the flop and the turn every hand is kept apart.
- On the river, hands are put into 63 groups by their strength on that board. The river cards that
  can follow a turn card are sorted into a few kinds that change the order of the hands in a similar
  way, and all cards of a kind are played alike.
- When river hands meet, the cards that a player holds do not change which groups the other one can
  be in, only how often they can be there at all.
- Each round of learning uses only some of the turn and river cards.

Only the flop's strategy is meant to be used. When the turn comes, `solver` works it out again.
"""

import ctypes
import multiprocessing
import os
from dataclasses import dataclass

import numpy as np

from pokerbot.game.boards import board_table
from pokerbot.game.cards import CARD, COMBOS, DECK
from pokerbot.shared.native import array, check, find_part, open_library, pointer, whole
from pokerbot.solving.betting import (
    RIVER_COMES, SHOWDOWN, Node, in_order, number, rows_of,
)
from pokerbot.solving.solver import COMBO_CARDS, Solution, _Cards, describe_habits, possible_hands

GROUPS = 64  # the last one is for hands that a card makes impossible


@dataclass
class _Layout:
    """The betting as plain arrays. `_flop.c` describes them."""

    nodes: list[Node]
    flop: np.ndarray
    turn: np.ndarray
    turn_starts: np.ndarray
    river: np.ndarray
    river_starts: np.ndarray
    river_amounts: np.ndarray
    slots: tuple[int, int, int]  # how many rows of regrets each street has

    def arrays(self) -> dict[str, np.ndarray]:
        """What the C part gets to know, by its names there."""
        return {"flop": self.flop, "turn": self.turn, "turn_starts": self.turn_starts,
                "river": self.river, "river_starts": self.river_starts,
                "river_amounts": self.river_amounts}

    def sizes(self) -> dict[str, int]:
        """The same for the numbers."""
        flop_slots, turn_slots, river_slots = self.slots
        tables = self.flop, self.turn, self.river
        return {"flop_rows": len(self.flop), "flop_slots": flop_slots,
                "turns": len(self.turn_starts) - 1, "turn_slots": turn_slots,
                "blocks": len(self.river_starts) - 1, "river_slots": river_slots,
                "most_moves": max(int(rows[:, 3].max(initial=1)) for rows in tables),
                "most_rows": int(np.diff(self.river_starts).max(initial=1))}


def _lay_out(root: Node, lanes: int) -> _Layout:
    """`lanes` is how many bettings on the river the C part works out side by side."""
    flop, flop_slots = number(root, 0)
    # After an all in, the betting on the later streets is nothing but the showdown.
    turns, turn_slots = [], 0
    for node in flop:
        if node.kind == RIVER_COMES:
            nodes, turn_slots = number(node.river, turn_slots)
            turns.append((node, nodes))
        elif node.kind == SHOWDOWN:
            turns.append((node, [node]))
    endings = [node for _, nodes in turns for node in nodes if node.kind in (RIVER_COMES, SHOWDOWN)]
    places, river_rows, river_starts, amounts, river_slots = _lay_out_rivers(endings, lanes)
    numbers = {id(node): turn for turn, (node, _) in enumerate(turns)}
    flop_rows = [(RIVER_COMES if row[0] == SHOWDOWN else row[0], *row[1:])
                 for row in rows_of(flop, numbers)]
    turn_rows = [row for _, nodes in turns for row in rows_of(nodes, places)]

    def table(rows):
        return np.array(rows, dtype=np.int64).reshape(-1, 6)

    return _Layout(
        flop, table(flop_rows), table(turn_rows),
        np.cumsum([0] + [len(nodes) for _, nodes in turns], dtype=np.int64),
        table(river_rows), np.array(river_starts, dtype=np.int64),
        np.array(amounts, dtype=np.float32).reshape(-1, lanes),
        (flop_slots, turn_slots, river_slots))


def _lay_out_rivers(endings: list[Node], lanes: int):
    """Put the river bettings after these endings of the turn into blocks.

    A block has up to `lanes` bettings of the same shape, which differ only by the amounts. This
    returns the place of each ending (block times `lanes`, plus lane), the rows of all blocks, the
    first row of each block, the amounts in each lane by row, and the number of slots.
    """
    shapes = {}
    for node in endings:
        river, _ = number(node.river, 0) if node.river else ([node], 0)
        shape = tuple(row[:4] for row in rows_of(river, {})) if node.river else ()
        shapes.setdefault(shape, []).append((node, river))
    places, rows, starts, amounts, slots = {}, [], [0], [], 0
    for alike in shapes.values():
        for i in range(0, len(alike), lanes):
            block = alike[i:i + lanes]
            for lane, (node, _) in enumerate(block):
                places[id(node)] = (len(starts) - 1) * lanes + lane
            node, river = block[0]
            if node.river:
                _, slots = number(node.river, slots)
                rows += rows_of(river, {})
            else:
                rows.append((SHOWDOWN, -1, 0, 0, slots, 0))
            for together in zip(*(river for _, river in block), strict=True):
                amounts.append([min(node.put_in) for node in together] + [0] * (lanes - len(block)))
            starts.append(len(rows))
    return places, rows, starts, amounts, slots


# The numeric part is in C.

class _Problem(ctypes.Structure):
    """Must match `Problem` in _flop.c."""

    _fields_ = [
        ("hands", whole), ("threads", whole), ("cards", pointer), ("ranges", pointer),
        ("alive", pointer), ("groups", pointer), ("kinds", pointer), ("kind_count", whole),
        ("flop", pointer), ("flop_rows", whole), ("flop_slots", whole), ("locks", pointer),
        ("locked", pointer), ("turn", pointer), ("turn_starts", pointer), ("turns", whole),
        ("turn_slots", whole), ("river", pointer), ("river_starts", pointer),
        ("river_amounts", pointer), ("blocks", whole), ("river_slots", whole),
        ("most_moves", whole), ("most_rows", whole), ("habit_shares", pointer),
        ("habits", pointer), ("turn_habit_shares", pointer), ("turn_habits", pointer),
        ("regrets", pointer), ("sums", pointer), ("turn_regrets", pointer),
        ("turn_sums", pointer), ("river_regrets", pointer), ("river_sums", pointer),
    ]


def load_library(path: str | None) -> ctypes.CDLL | None:
    library = open_library(path, "flop_problem_size", _Problem)
    if library is None:
        return None
    problem, numbers, floats = ctypes.POINTER(_Problem), array(np.int64), array(np.float32)
    library.flop_lanes.restype = whole
    library.flop_learn.argtypes = [problem, whole, whole, whole, numbers, numbers]
    library.flop_values.argtypes = [problem, ctypes.c_int, ctypes.c_int, numbers, numbers, floats]
    library.flop_prepare.argtypes = [numbers, numbers, numbers, whole, floats, floats,
                                     array(np.uint8)]
    return library


_library = load_library(find_part("solving._flop"))


def check_library() -> None:
    """Raise an error that says what to do if nothing can be solved here."""
    check(_library)


def usable_threads() -> int:
    """All processors, or one in a process that is itself one of several workers."""
    return 1 if multiprocessing.parent_process() else os.cpu_count() or 1


# Cards.

@dataclass(frozen=True)
class FlopHabits:
    """How a player tends to act on the flop and the turn, made by `FlopSolution.habits`.

    It means the same as `solver.Habits`. On the river they are free to play as well as they can.
    """

    shares: np.ndarray
    table: np.ndarray
    turn_shares: np.ndarray
    turn_table: np.ndarray

    def arrays(self) -> dict[str, np.ndarray]:
        """What the C part gets to know, by its names there."""
        return {"habit_shares": self.shares, "habits": self.table,
                "turn_habit_shares": self.turn_shares, "turn_habits": self.turn_table}


def _prepare(board: tuple[str, ...], cards: np.ndarray,
             weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each turn card, 1 for the hands still possible, and for each turn and river card, the
    group of each hand. `weights` is how much each hand counts when they are divided into equal
    groups."""
    used = np.array([CARD[card] for card in board], dtype=np.int64)
    left = np.setdiff1d(np.arange(len(DECK)), used)
    alive = np.empty((len(left), len(cards)), np.float32)
    groups = np.full((len(left), len(left), len(cards)), GROUPS - 1, np.uint8)
    if _library.flop_prepare(used, left, cards, len(cards), weights.astype(np.float32), alive,
                             groups):
        raise MemoryError("Not enough memory to solve this situation")
    return alive, groups


def _river_kinds(groups: np.ndarray, weights: np.ndarray, count: int) -> np.ndarray:
    """For each turn and river card, one of `count` kinds.

    River cards are alike if the hands end up in similar groups.
    """
    cards = len(groups)
    kinds = np.zeros((cards, cards), np.uint8)
    for turn in range(cards):
        rivers = np.delete(np.arange(cards), turn)
        places = groups[turn, rivers].astype(np.float32)
        possible = places < GROUPS - 1
        usual = (places * possible).sum(axis=0) / np.maximum(possible.sum(axis=0), 1)
        # A hand that is not possible with a river card says nothing about it.
        change = np.where(possible, places - usual, 0) * np.sqrt(weights)
        kinds[turn, rivers] = _put_together(change, count)
    return kinds


def _put_together(points: np.ndarray, count: int) -> np.ndarray:
    """Sort points, one in each row, into `count` kinds (k-means).

    This starts with points that are far apart, puts every other one with the closest of them, and
    then moves points between the kinds a few times.
    """
    products = points @ points.T
    sizes = np.diag(products)
    apart = sizes[:, None] + sizes[None, :] - 2 * products  # the squared distance of each pair
    chosen = [int(apart.sum(axis=1).argmin())]
    while len(chosen) < count:
        chosen.append(int(apart[:, chosen].min(axis=1).argmax()))
    kind = apart[:, chosen].argmin(axis=1)
    for _ in range(5):
        members = np.eye(count, dtype=np.float32)[kind]  # a column for each kind
        members /= np.maximum(members.sum(axis=0), 1)
        # The squared distance to the center of a kind is the average one to its members, less half
        # the average one between its members.
        to_members = apart @ members
        between = (members * to_members).sum(axis=0) / 2
        kind = np.where(members.any(axis=0), to_members - between, np.inf).argmin(axis=1)
    return kind


class FlopSolution(Solution):
    """The solved strategy for the flop. It is used like `solver.Solution`."""

    def __init__(self, board: tuple[str, ...], root: Node, ranges, rounds: int,
                 turn_cards: int = 8, river_cards: int = 6, river_kinds: int = 6,
                 locks: dict[tuple[int, ...], np.ndarray] | None = None,
                 threads: int | None = None, keep_later: bool = False,
                 habits: FlopHabits | None = None):
        """`root` comes from `build_flop`, and `ranges` and `locks` are as for `Solution`.

        Each round uses `turn_cards` turn cards and `river_cards` river cards for each of them.
        `keep_later` is only needed for `value`, `gain` and `habits`, and uses more memory. `habits`
        must come from a solution of the same betting on the same flop.
        """
        check_library()
        if len(board) != 3:
            raise ValueError("Only the flop can be solved here")
        combos = possible_hands(board)
        self._cards = _Cards(combos, COMBO_CARDS[combos])
        shares = self._weigh(ranges)
        # Hands that nobody is likely to hold still get their part of the groups.
        alive, groups = _prepare(board, self._cards.cards, shares.sum(axis=0) + 2 / len(COMBOS))
        kinds = _river_kinds(groups, self._ranges.sum(axis=0), river_kinds)
        self._board, self._layout = tuple(board), _lay_out(root, _library.flop_lanes())
        layout, count = self._layout, len(alive)
        slots, turn_slots, river_slots = layout.slots
        shape, turn_shape = (slots, len(combos)), (count, turn_slots, len(combos))
        river_shape = count, river_kinds, river_slots, GROUPS, _library.flop_lanes()
        self._sums = np.zeros(shape, np.float32)
        if habits and [table.shape for table in habits.arrays().values()] != [
                (len(layout.flop),), shape, (len(layout.turn),), turn_shape]:
            raise ValueError("The habits belong to another situation")
        arrays = {
            "alive": alive, "groups": groups, "kinds": kinds, **layout.arrays(),
            **self._fixed(layout.nodes, locks), **(habits.arrays() if habits else {}),
            "turn_regrets": np.zeros(turn_shape, np.float32),
            "turn_sums": np.zeros(turn_shape, np.float32) if keep_later else None,
            "river_regrets": np.zeros(river_shape, np.float32),
            "river_sums": np.zeros(river_shape, np.float32) if keep_later else None}
        problem = _Problem(threads=threads or usable_threads(), kind_count=river_kinds,
                           **layout.sizes())
        rng = np.random.default_rng(1)
        self._orders = rng.permutation(count), np.array(
            [rng.permutation(np.delete(np.arange(count), turn)) for turn in range(count)])
        self._learn(_library.flop_learn, (rounds, turn_cards, river_cards, *self._orders),
                    problem, arrays, keep=keep_later)

    def habits(self, player: int, ask) -> FlopHabits:
        """Describe how `player` tends to act, as `Solution.habits` does.

        `before` is None on the flop, and has the moves there if the node is on the turn. Then the
        layers of `chances` and `strength` are the turn cards.
        """
        if not self._can_measure:
            raise ValueError("Solve with keep_later to describe habits")
        layout, combos = self._layout, self._cards.combos
        turn_sums = self._arrays["turn_sums"]
        result = FlopHabits(np.zeros(len(layout.flop), np.float32), np.zeros_like(self._sums),
                            np.zeros(len(layout.turn), np.float32), np.zeros_like(turn_sums))
        describe_habits(layout.nodes, None, player, ask, self._sums,
                        board_table(self._board).strength[combos], result.shares, result.table)
        left = [card for card in DECK if card not in self._board]
        strength = np.array([board_table((*self._board, card)).strength[combos] for card in left])
        comes = [node for node in layout.nodes if node.kind in (RIVER_COMES, SHOWDOWN)]
        for start, node in zip(layout.turn_starts, comes):
            if node.kind == RIVER_COMES:
                describe_habits(in_order(node.river), node.path, player, ask, turn_sums, strength,
                                result.turn_shares[start:], result.turn_table)
        return result

    def _hand_values(self, seat: int, best: bool) -> np.ndarray:
        values = np.empty(len(self._cards.cards), np.float32)
        if _library.flop_values(self._problem, seat, best, *self._orders, values):
            raise MemoryError("Not enough memory to measure this situation")
        return values
