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
import importlib.util
import multiprocessing
import os
from dataclasses import dataclass, replace

import numpy as np

from pokerbot.boards import board_table
from pokerbot.cards import COMBOS, DECK
from pokerbot.solver import (
    ACTS, RIVER_COMES, SHOWDOWN, SMALLEST_SHARE, BotSizes, Node, Sizes, Solution, build,
    describe_habits)
from pokerbot.table import STACK

GROUPS = 64  # the last one is for hands that a card makes impossible
_NUMBER = {card: number for number, card in enumerate(DECK)}
_COMBO_CARDS = np.array([[_NUMBER[a], _NUMBER[b]] for a, b in COMBOS], dtype=np.int64)


def build_flop(level: int, first: int, flop: Sizes, turn: Sizes, river: Sizes, extra=None,
               stack: int = STACK, bot: BotSizes | None = None) -> Node:
    """The betting from the flop on. The arguments are those of `solver.build`."""
    root = build(level, first, flop, turn, extra, stack, bot)
    for node in _in_order(root):
        if node.kind == RIVER_COMES:  # here: the turn
            node.river = build(node.put_in[0], first, turn, river, stack=stack,
                               bot=bot and bot.next)
    return root


def _in_order(root: Node) -> list[Node]:
    """All nodes of one street, parents first, with the children of each node side by side."""
    order = [root]
    for node in order:
        order.extend(node.children)
    return order


def _number(root: Node, first_slot: int) -> tuple[list[Node], int]:
    """Number the nodes of one street, and give each its rows. Returns the next free row too."""
    nodes = _in_order(root)
    for number, node in enumerate(nodes):
        node.number, node.slot = number, first_slot
        first_slot += len(node.children)
    return nodes, first_slot


def _rows(nodes: list[Node], numbers: dict[int, int]) -> list[tuple[int, ...]]:
    return [(node.kind, node.player,
             node.children[0].number if node.children else numbers.get(id(node), 0),
             len(node.children), node.slot, min(node.put_in)) for node in nodes]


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


def _lay_out(root: Node, lanes: int) -> _Layout:
    flop, flop_slots = _number(root, 0)
    # After an all in, the betting on the later streets is nothing but the showdown.
    turns, turn_slots = [], 0
    for node in flop:
        if node.kind == RIVER_COMES:
            nodes, turn_slots = _number(node.river, turn_slots)
            turns.append((node, nodes))
        elif node.kind == SHOWDOWN:
            turns.append((node, [node]))
    # Endings whose river betting has the same shape can share a block.
    shapes = {}
    for _, nodes in turns:
        for node in nodes:
            if node.kind in (RIVER_COMES, SHOWDOWN):
                river, _ = _number(node.river, 0) if node.river else ([node], 0)
                shape = tuple(row[:4] for row in _rows(river, {})) if node.river else ()
                shapes.setdefault(shape, []).append((node, river))
    places, rows, starts, amounts, river_slots = {}, [], [0], [], 0
    for endings in shapes.values():
        for i in range(0, len(endings), lanes):
            block = endings[i:i + lanes]
            for lane, (node, _) in enumerate(block):
                places[id(node)] = (len(starts) - 1) * lanes + lane
            if block[0][0].kind == SHOWDOWN:
                rows.append((SHOWDOWN, -1, 0, 0, river_slots, 0))
                amounts.append([min(node.put_in) for node, _ in block] + [0] * (lanes - len(block)))
            else:
                _, end = _number(block[0][0].river, river_slots)
                rows += _rows(block[0][1], {})
                river_slots = end
                for together in zip(*(river for _, river in block), strict=True):
                    amounts.append([min(node.put_in) for node in together]
                                   + [0] * (lanes - len(block)))
            starts.append(len(rows))
    numbers = {id(node): number for number, (node, _) in enumerate(turns)}
    flop_rows = [(RIVER_COMES if row[0] == SHOWDOWN else row[0], *row[1:])
                 for row in _rows(flop, numbers)]
    turn_rows = [row for _, nodes in turns for row in _rows(nodes, places)]

    def table(rows):
        return np.array(rows, dtype=np.int64).reshape(-1, 6)

    return _Layout(
        flop, table(flop_rows), table(turn_rows),
        np.cumsum([0] + [len(nodes) for _, nodes in turns], dtype=np.int64),
        table(rows), np.array(starts, dtype=np.int64),
        np.array(amounts, dtype=np.float32).reshape(-1, lanes),
        (flop_slots, turn_slots, river_slots))


# The numeric part is in C.

_pointer, _whole = ctypes.c_void_p, ctypes.c_int64


class _Problem(ctypes.Structure):
    """Must match `Problem` in _flop.c."""

    _fields_ = [
        ("hands", _whole), ("threads", _whole), ("cards", _pointer), ("ranges", _pointer),
        ("alive", _pointer), ("groups", _pointer), ("kinds", _pointer),
        ("kind_count", _whole), ("flop", _pointer), ("flop_rows", _whole), ("flop_slots", _whole),
        ("locks", _pointer), ("locked", _pointer), ("turn", _pointer), ("turn_starts", _pointer),
        ("turns", _whole), ("turn_slots", _whole), ("river", _pointer), ("river_starts", _pointer),
        ("river_amounts", _pointer), ("blocks", _whole), ("river_slots", _whole),
        ("habit_shares", _pointer), ("habits", _pointer), ("turn_habit_shares", _pointer),
        ("turn_habits", _pointer), ("regrets", _pointer), ("sums", _pointer),
        ("turn_regrets", _pointer),
        ("turn_sums", _pointer), ("river_regrets", _pointer), ("river_sums", _pointer),
    ]


def _array(dtype):
    return np.ctypeslib.ndpointer(dtype, flags="C_CONTIGUOUS")


def load_library(path: str | None) -> ctypes.CDLL | None:
    """The compiled C part, or None if it is missing or its memory layout is not `_Problem`'s."""
    if path is None:
        return None
    library = ctypes.CDLL(path)
    size = getattr(library, "flop_problem_size", None)
    if size is None:
        return None
    size.restype = _whole
    if size() != ctypes.sizeof(_Problem):
        return None
    library.flop_lanes.restype = _whole
    library.flop_learn.argtypes = [ctypes.POINTER(_Problem), _whole, _whole, _whole,
                                   _array(np.int64), _array(np.int64)]
    library.flop_values.argtypes = [ctypes.POINTER(_Problem), ctypes.c_int, ctypes.c_int,
                                    _array(np.int64), _array(np.int64), _array(np.float32)]
    library.flop_prepare.argtypes = [
        _array(np.int64), _array(np.int64), _array(np.int64), _whole, _array(np.float32),
        _array(np.float32), _array(np.uint8)]
    return library


_found = importlib.util.find_spec("pokerbot._flop")
_library = load_library(_found.origin if _found else None)


def check_library() -> None:
    """Raise an error that says what to do if no flop can be solved here."""
    if _library is None:
        raise RuntimeError("The flop solver's C part is missing or out of date. Install a C "
                           "compiler and run `pip install -e .` again.")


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


@dataclass(frozen=True)
class _Cards:
    """What the solver needs to know about one flop."""

    combos: np.ndarray  # which of the 1,326 hands each column of a table stands for
    cards: np.ndarray  # their two card numbers
    alive: np.ndarray | None  # for each turn card, 1 for the hands still possible
    groups: np.ndarray | None  # for each turn and river card, the group of each hand


def _prepare(board: tuple[str, ...], weights: np.ndarray) -> _Cards:
    """`weights` is how much each of `COMBOS` counts when hands are divided into equal groups."""
    used = [_NUMBER[card] for card in board]
    combos = np.flatnonzero(~np.isin(_COMBO_CARDS, used).any(axis=1))
    left = np.array([card for card in range(len(DECK)) if card not in used], dtype=np.int64)
    count, cards = len(combos), _COMBO_CARDS[combos]
    alive = np.empty((len(left), count), np.float32)
    groups = np.full((len(left), len(left), count), GROUPS - 1, np.uint8)
    if _library.flop_prepare(np.array(used, dtype=np.int64), left, cards, count,
                             weights[combos].astype(np.float32), alive, groups):
        raise MemoryError("Not enough memory to solve this flop")
    return _Cards(combos, cards, alive, groups)


def _river_kinds(groups: np.ndarray, weights: np.ndarray, count: int) -> np.ndarray:
    """For each turn and river card, one of `count` kinds.

    River cards are alike if the hands end up in similar groups. This starts with river cards that
    are far apart, puts every other one with the closest of them, and then moves cards between the
    kinds a few times (k-means).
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
        products = change @ change.T
        sizes = np.diag(products)
        apart = sizes[:, None] + sizes[None, :] - 2 * products
        chosen = [int(apart.sum(axis=1).argmin())]
        while len(chosen) < count:
            chosen.append(int(apart[:, chosen].min(axis=1).argmax()))
        kind = apart[:, chosen].argmin(axis=1)
        for _ in range(5):
            members = np.eye(count, dtype=np.float32)[kind]
            members /= np.maximum(members.sum(axis=0), 1)
            to_center = apart @ members
            spread = (members * to_center).sum(axis=0) / 2
            kind = np.where(members.any(axis=0), to_center - spread, np.inf).argmin(axis=1)
        kinds[turn, rivers] = kind
    return kinds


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
        shares = np.asarray(ranges, dtype=np.float64).copy()
        shares[:, np.isin(_COMBO_CARDS, [_NUMBER[card] for card in board]).any(axis=1)] = 0
        if not (shares.sum(axis=1) > 0).all():
            raise ValueError("A player has no possible hand")
        shares /= shares.sum(axis=1, keepdims=True)
        # Hands that nobody is likely to hold still get their part of the groups.
        cards = _prepare(tuple(board), shares.sum(axis=0) + 2 / len(COMBOS))
        hands = len(cards.combos)
        self._cards, self._locks = cards, dict(locks or {})
        self._ranges = np.ascontiguousarray(
            np.maximum(shares[:, cards.combos], SMALLEST_SHARE), np.float32)
        layout = _lay_out(root, _library.flop_lanes())
        self._nodes = {node.path: node for node in layout.nodes if node.kind == ACTS}
        lock_rows, locked = np.full(len(layout.flop), -1, dtype=np.int64), []
        for path, strategy in self._locks.items():
            node = self._nodes[path]
            if strategy.shape != (len(COMBOS), len(node.moves)):
                raise ValueError(f"The fixed strategy at {path} has the wrong shape")
            lock_rows[node.number] = sum(map(len, locked))
            locked.append(strategy[cards.combos].T)
        kinds = _river_kinds(cards.groups, self._ranges.sum(axis=0), river_kinds)
        slots, turn_slots, river_slots = layout.slots
        turn_shape = len(cards.alive), turn_slots, hands
        river_shape = len(cards.alive), river_kinds, river_slots, GROUPS, _library.flop_lanes()
        self._sums = np.zeros((slots, hands), np.float32)
        if habits and ((len(habits.shares), habits.table.shape, len(habits.turn_shares),
                        habits.turn_table.shape) !=
                       (len(layout.flop), self._sums.shape, len(layout.turn), turn_shape)):
            raise ValueError("The habits belong to another situation")
        self._board, self._layout = tuple(board), layout
        self._can_measure = keep_later
        self._arrays = {  # kept here so that the memory stays valid
            "cards": cards.cards, "ranges": self._ranges,
            "alive": cards.alive, "groups": cards.groups, "kinds": kinds, "flop": layout.flop,
            "locks": lock_rows,
            "locked": np.ascontiguousarray(np.concatenate(locked), np.float32) if locked else None,
            "turn": layout.turn, "turn_starts": layout.turn_starts, "river": layout.river,
            "river_starts": layout.river_starts, "river_amounts": layout.river_amounts,
            "habit_shares": habits and habits.shares, "habits": habits and habits.table,
            "turn_habit_shares": habits and habits.turn_shares,
            "turn_habits": habits and habits.turn_table,
            "regrets": np.zeros((slots, hands), np.float32), "sums": self._sums,
            "turn_regrets": np.zeros(turn_shape, np.float32),
            "turn_sums": np.zeros(turn_shape, np.float32) if keep_later else None,
            "river_regrets": np.zeros(river_shape, np.float32),
            "river_sums": np.zeros(river_shape, np.float32) if keep_later else None,
        }
        if not all(a is None or a.flags.c_contiguous for a in self._arrays.values()):
            raise ValueError("The C code needs tables stored row by row")
        self._problem = _Problem(
            hands=hands, threads=threads or usable_threads(), kind_count=river_kinds,
            flop_rows=len(layout.flop), flop_slots=slots, turns=len(layout.turn_starts) - 1,
            turn_slots=turn_slots, blocks=len(layout.river_starts) - 1, river_slots=river_slots,
            **{name: None if array is None else array.ctypes.data
               for name, array in self._arrays.items()})
        rng, count = np.random.default_rng(1), len(cards.alive)
        self._turn_order = rng.permutation(count)
        self._river_order = np.array([rng.permutation(np.delete(np.arange(count), turn))
                                      for turn in range(count)])
        if _library.flop_learn(self._problem, rounds, turn_cards, river_cards, self._turn_order,
                               self._river_order):
            raise MemoryError("Not enough memory to solve this flop")
        if not np.isfinite(self._sums).all():
            raise FloatingPointError("The solver's numbers got out of range")
        if not keep_later:
            self._problem = self._arrays = None  # frees the large tables
            self._cards = replace(cards, alive=None, groups=None)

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
        for number, node in enumerate(comes):
            if node.kind == RIVER_COMES:
                start = layout.turn_starts[number]
                describe_habits(_in_order(node.river), node.path, player, ask, turn_sums, strength,
                                result.turn_shares[start:], result.turn_table)
        return result

    def _hand_values(self, seat: int, best: bool) -> np.ndarray:
        values = np.empty(len(self._cards.cards), np.float32)
        if _library.flop_values(self._problem, seat, best, self._turn_order, self._river_order,
                                values):
            raise MemoryError("Not enough memory to measure this flop")
        return values
