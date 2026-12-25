"""Work out a near-equilibrium strategy for one exact turn or river situation.

The caller gives the board, the chips each player has put in, and how likely each player is to
hold every hand. The solver then plays that situation against itself many times and lets both
sides learn from their regrets (discounted CFR, Brown and Sandholm, 2019,
https://arxiv.org/abs/1809.04040). Every one of the 1,326 hands is kept apart, so cards are not
grouped. Only the bet sizes are limited.

On the turn, the betting on every possible river card is part of the solution. To save time,
each round of learning uses only some of the river cards and works through all of them in turn.

Betting is described by moves: `FOLD_MOVE`, `CALL_MOVE` for a check or call, and otherwise the
total bet on the street that a raise makes ("raise to").
"""

import ctypes
import importlib.util
import math
from dataclasses import dataclass, field
from functools import cached_property, lru_cache

import eval7
import numpy as np

from pokerbot.boards import board_table
from pokerbot.cards import COMBOS, DECK, EVAL7
from pokerbot.table import BIG_BLIND, STACK

FOLD_MOVE, CALL_MOVE = -1, 0
ACTS, FOLDED, SHOWDOWN, RIVER_COMES = range(4)

_NUMBER = {card: number for number, card in enumerate(DECK)}
_COMBO_CARDS = np.array([[_NUMBER[a], _NUMBER[b]] for a, b in COMBOS], dtype=np.int64)
# No hand is ever ruled out completely, so that the strategy has an answer for all of them.
SMALLEST_SHARE = 1e-6


@dataclass(frozen=True, slots=True)
class Sizes:
    """The bets and raises to consider on a street, as shares of the pot, and when to add all in."""

    bets: tuple[float, ...]
    raises: tuple[float, ...]
    most_raises: int = 3  # after this many bets and raises on the street, only all in is left
    # A raise that would use at least this share of the chips a player has left becomes all in.
    all_in_from: float = 0.67
    # All in is left out where it is more than this many pots. Such bets are rarely right, and
    # they make small pots much slower to solve.
    all_in_until: float = math.inf


@dataclass(frozen=True, slots=True)
class BotSizes:
    """Sizes for the player in one seat only. `next` holds those for the river during the turn."""

    seat: int
    sizes: Sizes
    next: "BotSizes | None" = None


@dataclass(eq=False, slots=True)
class Node:
    """A betting situation. Seats are numbered as at the table."""

    kind: int
    player: int  # who acts, or who folded
    put_in: tuple[int, int]  # in the whole hand
    path: tuple[int, ...]  # the moves on this street that lead here
    moves: tuple[int, ...] = ()
    children: list["Node"] = field(default_factory=list)
    river: "Node | None" = None  # the betting after the river card
    number: int = -1
    slot: int = -1  # where this situation's rows start


def build(level: int, first: int, sizes: Sizes, river: Sizes | None = None,
          extra: dict[tuple[int, ...], tuple[int, ...]] | None = None,
          stack: int = STACK, bot: BotSizes | None = None) -> Node:
    """The betting on a street that starts with `level` chips in from each player.

    `river` gives the sizes for the river if this is the turn. `extra` adds raises, by path.
    `stack` is what both players started the hand with. `bot` gives one player other sizes.
    """
    extra = extra or {}

    def add(path, bets, player, step, raises, checked) -> Node:
        put_in = (level + bets[0], level + bets[1])
        node = Node(ACTS, player, put_in, path)
        mine, theirs = bets[player], bets[1 - player]
        moves = [CALL_MOVE] if mine == theirs else [FOLD_MOVE, CALL_MOVE]
        limit = stack - level
        choice = bot.sizes if bot and player == bot.seat else sizes
        if theirs < limit:
            lowest = min(limit, theirs + step)
            pot_after_call = 2 * (level + theirs)
            amounts = {limit} if limit - theirs <= choice.all_in_until * pot_after_call else set()
            if raises < choice.most_raises:
                for share in choice.raises if raises else choice.bets:
                    amount = max(lowest, theirs + round(share * pot_after_call))
                    close = amount - mine >= choice.all_in_from * (limit - mine)
                    amounts.add(limit if close else amount)
            amounts.update(extra.get(path, ()))
            moves += sorted(amounts)
        node.moves = tuple(moves)
        for move in moves:
            after = (*path, move)
            if move == FOLD_MOVE:
                child = Node(FOLDED, player, put_in, after)
            elif move == CALL_MOVE:
                matched = (level + theirs,) * 2
                if not checked and mine == theirs:
                    child = add(after, bets, 1 - player, step, raises, True)
                elif river is not None and matched[0] < stack:
                    child = Node(RIVER_COMES, -1, matched, after)
                    child.river = build(matched[0], first, river, stack=stack, bot=bot and bot.next)
                else:
                    child = Node(SHOWDOWN, -1, matched, after)
            else:
                raised = (move, theirs) if player == 0 else (theirs, move)
                child = add(after, raised, 1 - player, max(step, move - theirs), raises + 1, True)
            node.children.append(child)
        return node

    return add((), (0, 0), first, BIG_BLIND, 0, False)


def _in_order(root: Node) -> list[Node]:
    order = [root]
    for node in order:
        order.extend(node.children)
    return order


def _number(root: Node, first_number: int, first_slot: int) -> list[Node]:
    """All nodes of one street, parents first, with the children of each node side by side."""
    order = _in_order(root)
    for node in order:
        node.number, node.slot = first_number, first_slot
        first_number += 1
        first_slot += len(node.children)
    return order


def _lay_out(root: Node):
    """The betting as plain arrays: one row per node, then the first row and slot of each street.

    Street 0 is the one to solve. The others are the river betting after each turn ending.
    """
    streets = [_number(root, 0, 0)]
    endings = [node for node in streets[0] if node.kind == RIVER_COMES]
    rows, slots = len(streets[0]), 0
    for node in endings:
        streets.append(_number(node.river, rows, slots))
        rows += len(streets[-1])
        slots += sum(len(n.children) for n in streets[-1])
    which = {id(node): i + 1 for i, node in enumerate(endings)}
    table = np.array([[
        node.kind, node.player, node.children[0].number if node.children else which.get(id(node), 0),
        len(node.children), node.slot, min(node.put_in),
    ] for street in streets for node in street], dtype=np.int64)
    starts = np.cumsum([0] + [len(street) for street in streets])
    first_slots = sum(len(node.children) for node in streets[0])
    return streets[0], table, starts, first_slots, slots


# The numeric part is in C.

_pointer, _whole = ctypes.c_void_p, ctypes.c_int64


class _Problem(ctypes.Structure):
    """Must match `Problem` in _solver.c."""

    _fields_ = [
        ("table", _pointer), ("starts", _pointer), ("streets", _whole), ("ranges", _pointer),
        ("hands", _whole), ("cards", _pointer), ("ends", _pointer), ("end_count", _whole),
        ("equity", _pointer), ("regrets", _pointer), ("sums", _pointer), ("locks", _pointer),
        ("locked", _pointer), ("habit_shares", _pointer), ("habits", _pointer),
        ("river_habits", _pointer), ("river_cards", _whole), ("river_hands", _whole),
        ("river_slots", _whole), ("river_index", _pointer), ("river_ends", _pointer),
        ("river_end_counts", _pointer), ("river_end_width", _whole),
        ("river_regrets", _pointer), ("river_sums", _pointer),
        ("most_rows", _whole), ("most_moves", _whole),
        *((f"space_{i}", _pointer) for i in range(7)),  # the C code fills these in itself
    ]


def _array(dtype):
    return np.ctypeslib.ndpointer(dtype, flags="C_CONTIGUOUS")


def _describe_functions(library) -> None:
    library.solver_learn.argtypes = [ctypes.POINTER(_Problem), _whole, _whole, _array(np.int64)]
    library.solver_values.argtypes = [ctypes.POINTER(_Problem), ctypes.c_int, ctypes.c_int,
                                      _array(np.int64), _array(np.float32)]
    library.solver_compatible.argtypes = [_array(np.int64), _array(np.float32), _whole,
                                          _array(np.float64)]
    library.solver_compatible.restype = None
    library.solver_equity.argtypes = [
        _array(np.int64), _whole, _array(np.int64), _array(np.int64), _array(np.int64),
        _whole, _whole, _whole, _array(np.float32)]
    library.solver_equity.restype = None


def load_library(path: str | None) -> ctypes.CDLL | None:
    """The compiled C part, or None if it is missing or its memory layout is not `_Problem`'s."""
    if path is None:
        return None
    library = ctypes.CDLL(path)
    size = getattr(library, "solver_problem_size", None)
    if size is None:
        return None
    size.restype = _whole
    if size() != ctypes.sizeof(_Problem):
        return None
    _describe_functions(library)
    return library


_found = importlib.util.find_spec("pokerbot._solver")
_library = load_library(_found.origin if _found else None)


def check_library() -> None:
    """Raise an error that says what to do if nothing can be solved here."""
    if _library is None:
        raise RuntimeError("The solver's C part is missing or out of date. Install a C "
                           "compiler and run `pip install -e .` again.")


# Cards.

@lru_cache(maxsize=1024)
def _ranked(board: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    """The hands possible on a full board, weak to strong, and where each run of ties ends."""
    shared = [EVAL7[card] for card in board]
    used = [_NUMBER[card] for card in board]
    free = np.flatnonzero(~np.isin(_COMBO_CARDS, used).any(axis=1))
    values = np.array([eval7.evaluate([EVAL7[COMBOS[i][0]], EVAL7[COMBOS[i][1]], *shared])
                       for i in free], dtype=np.int64)
    order = np.argsort(values, kind="stable")
    ranked = values[order]
    return free[order], np.append(np.flatnonzero(np.diff(ranked)) + 1, len(ranked))


@dataclass(frozen=True)
class _Cards:
    """What the solver needs to know about one board."""

    combos: np.ndarray  # which of the 1,326 hands each column of a table stands for
    cards: np.ndarray  # their two card numbers
    ends: np.ndarray | None  # river: where each run of equal hands ends, from weak to strong
    equity: np.ndarray | None = None  # turn: average result over the river cards
    river_index: np.ndarray | None = None  # turn: the hands left per river card, weak to strong
    river_ends: np.ndarray | None = None
    river_end_counts: np.ndarray | None = None

    @cached_property
    def strength(self) -> np.ndarray:
        """The share of possible hands that each one beats, counting ties as half."""
        if self.ends is None:
            board = [card for i, card in enumerate(DECK) if i not in self.cards]
            return board_table(tuple(board)).strength[self.combos]
        return _beaten(self.ends)

    @cached_property
    def river_strength(self) -> np.ndarray:
        """The same after each river card."""
        return np.array([_beaten(ends[:count]) for ends, count in
                         zip(self.river_ends, self.river_end_counts)])


def _beaten(ends: np.ndarray) -> np.ndarray:
    starts = np.append(0, ends[:-1])
    return np.repeat((starts + ends) / 2 / ends[-1], ends - starts)


@lru_cache(maxsize=4)
def _prepare(board: tuple[str, ...]) -> _Cards:
    if len(board) == 5:
        combos, ends = _ranked(tuple(sorted(board)))
        return _Cards(combos, _COMBO_CARDS[combos], ends)
    used = [_NUMBER[card] for card in board]
    combos = np.flatnonzero(~np.isin(_COMBO_CARDS, used).any(axis=1))
    rows = np.full(len(COMBOS), -1)
    rows[combos] = np.arange(len(combos))
    ranked = [_ranked(tuple(sorted((*board, card)))) for card in DECK if card not in board]
    index = np.array([rows[hands] for hands, _ in ranked])
    counts = np.array([len(ends) for _, ends in ranked])
    river_ends = np.zeros((len(ranked), counts.max()), np.int64)
    for card, (_, ends) in enumerate(ranked):
        river_ends[card, :len(ends)] = ends
    cards = _COMBO_CARDS[combos]
    equity = np.empty((len(combos), len(combos)), np.float32)
    _library.solver_equity(cards, len(cards), index, river_ends, counts, *index.shape,
                           river_ends.shape[1], equity)
    return _Cards(combos, cards, None, equity, index, river_ends, counts)


@dataclass(frozen=True)
class Habits:
    """How a player tends to act, made by `Solution.habits`.

    With the chance in `shares` (one per situation) they follow the tables, and otherwise they
    are free to play as well as they can. This is "data biased response" (Johanson and Bowling,
    2009, https://proceedings.mlr.press/v5/johanson09a.html).
    """

    shares: np.ndarray
    table: np.ndarray
    river: np.ndarray | None


def describe_habits(nodes, before, player, ask, sums, strength, shares, table) -> None:
    """Fill in `shares` and `table` for one street of `Solution.habits`, which explains the rest."""
    for node in nodes:
        if node.kind != ACTS or node.player != player:
            continue
        rows = slice(node.slot, node.slot + len(node.moves))
        weights = np.moveaxis(sums[..., rows, :], -2, 0)
        total = weights.sum(axis=0)
        chances = np.where(total > 0, weights / np.where(total > 0, total, 1),
                           np.float32(1 / len(node.moves)))
        share, habit = ask(node, before, chances, strength)
        if not np.allclose(habit.sum(axis=0), 1, atol=1e-3):
            raise ValueError(f"The habit at {node.path} does not add up to 1")
        shares[node.number] = share
        table[..., rows, :] = np.moveaxis(habit, 0, -2)


class Solution:
    """The solved strategy for one street."""

    def __init__(self, board: tuple[str, ...], root: Node, ranges, rounds: int,
                 cards_per_round: int = 48, locks: dict[tuple[int, ...], np.ndarray] | None = None,
                 keep_rivers: bool = False, habits: Habits | None = None, stack: int = STACK):
        """`ranges[seat]` is how likely each of `COMBOS` is, on any scale.

        `locks` fixes the strategy at some paths, as tables from `strategy`. `keep_rivers` is
        only needed for `value`, `gain` and `habits`, and uses more memory. `habits` must come
        from a solution of the same betting on the same board. `stack` must be the one that
        `root` was built with.
        """
        check_library()
        if len(board) not in (4, 5):
            raise ValueError("Only the turn and the river can be solved")
        cards = _prepare(tuple(board))
        self._cards, self._locks = cards, dict(locks or {})
        nodes, table, starts, slots, river_slots = _lay_out(root)
        if len(board) == 5 and river_slots:
            raise ValueError("There is no card to come after the river")
        if len(board) == 4 and any(node.kind == SHOWDOWN and min(node.put_in) < stack
                                   for node in nodes):
            raise ValueError("The turn needs the river's bet sizes too")
        self._nodes = {node.path: node for node in nodes if node.kind == ACTS}
        hands = len(cards.combos)
        shares = np.asarray(ranges, dtype=np.float64)[:, cards.combos]
        if not (shares.sum(axis=1) > 0).all():
            raise ValueError("A player has no possible hand")
        shares = shares / shares.sum(axis=1, keepdims=True)
        self._ranges = np.ascontiguousarray(np.maximum(shares, SMALLEST_SHARE), np.float32)
        lock_rows, locked = np.full(int(starts[1]), -1), []
        for path, strategy in self._locks.items():
            node = self._nodes[path]
            if strategy.shape != (len(COMBOS), len(node.moves)):
                raise ValueError(f"The fixed strategy at {path} has the wrong shape")
            lock_rows[node.number] = sum(map(len, locked))
            locked.append(strategy[cards.combos].T)
        self._root, self._starts = root, starts
        self._sums = np.zeros((slots, hands), np.float32)
        river_shape = (0, 0, 0)
        if river_slots:
            river_shape = (len(cards.river_index), river_slots, cards.river_index.shape[1])
        kept = np.zeros(river_shape, np.float32) if keep_rivers else None
        self._can_measure = keep_rivers or not river_slots
        if habits and ((len(habits.shares), habits.table.shape) != (len(table), (slots, hands)) or
                       (river_slots and habits.river.shape != river_shape)):
            raise ValueError("The habits belong to another situation")
        self._arrays = {  # kept here so that the memory stays valid
            "table": table, "starts": starts, "ranges": self._ranges, "cards": cards.cards,
            "ends": cards.ends, "equity": cards.equity,
            "regrets": np.zeros((slots, hands), np.float32), "sums": self._sums,
            "locks": lock_rows,
            "locked": np.ascontiguousarray(np.concatenate(locked), np.float32) if locked else None,
            "habit_shares": habits and habits.shares, "habits": habits and habits.table,
            "river_habits": habits and habits.river,
            "river_index": cards.river_index, "river_ends": cards.river_ends,
            "river_end_counts": cards.river_end_counts,
            "river_regrets": np.zeros(river_shape, np.float32), "river_sums": kept,
        }
        if not all(a is None or a.flags.c_contiguous for a in self._arrays.values()):
            raise ValueError("The C code needs tables stored row by row")
        self._problem = _Problem(
            streets=len(starts) - 1, hands=hands,
            end_count=0 if cards.ends is None else len(cards.ends),
            river_cards=river_shape[0], river_slots=river_slots, river_hands=river_shape[2],
            river_end_width=0 if cards.river_ends is None else cards.river_ends.shape[1],
            most_rows=int(np.diff(starts).max()), most_moves=int(table[:, 3].max()),
            **{name: None if array is None else array.ctypes.data
               for name, array in self._arrays.items()})
        order = np.random.default_rng(1).permutation(max(1, river_shape[0]))
        if _library.solver_learn(self._problem, rounds, min(cards_per_round, river_shape[0]),
                                 order):
            raise MemoryError("Not enough memory to solve this situation")
        if not np.isfinite(self._sums).all():
            raise FloatingPointError("The solver's numbers got out of range")
        if not self._can_measure:
            self._problem = self._arrays = None  # frees the large tables

    def node(self, path: tuple[int, ...]) -> Node:
        return self._nodes[tuple(path)]

    def strategy(self, path: tuple[int, ...]) -> np.ndarray:
        """The chance of each of the node's moves (columns) with each of `COMBOS` (rows).

        Hands that use a board card get a row of zeros.
        """
        node = self.node(path)
        if node.path in self._locks:
            return self._locks[node.path]
        weights = self._sums[node.slot:node.slot + len(node.moves)].astype(np.float64)
        total = weights.sum(axis=0)
        result = np.zeros((len(COMBOS), len(node.moves)))
        result[self._cards.combos] = np.where(total > 0, weights / np.where(total > 0, total, 1),
                                        1 / len(node.moves)).T
        return result

    def habits(self, player: int, ask) -> Habits:
        """Describe how `player` tends to act, starting from this solution.

        `ask(node, before, chances, strength)` is called for each of their situations. `before`
        lists the moves on the turn if the node is on the river after it, and is None otherwise.
        `chances` has a row for each move and a column for each hand, with a layer for each river
        card in between if `before` is given. `strength` is the share of possible hands that each
        hand beats, in the same shape without the moves. It returns how much of the player's play
        follows the habit, from 0 to 1, and the habit in the shape of `chances`.
        """
        if not self._can_measure:
            raise ValueError("Solve with keep_rivers to describe habits")
        shares = np.zeros(int(self._starts[-1]), np.float32)
        table = np.zeros_like(self._sums)

        cards = self._cards
        nodes = _in_order(self._root)
        describe_habits(nodes, None, player, ask, self._sums, cards.strength, shares, table)
        if cards.river_index is None:
            return Habits(shares, table, None)
        river_sums = self._arrays["river_sums"]
        river = np.zeros_like(river_sums)
        for node in nodes:
            if node.kind == RIVER_COMES:
                describe_habits(_in_order(node.river), node.path, player, ask, river_sums,
                                cards.river_strength, shares, river)
        return Habits(shares, table, river)

    def value(self, seat: int, best: bool = False) -> float:
        """What `seat` wins on average in chips, playing the solution or the best reply to it."""
        if not self._can_measure:
            raise ValueError("Solve with keep_rivers to measure this")
        cards = self._cards.cards
        values, chance = self._hand_values(seat, best), np.empty(len(cards))
        _library.solver_compatible(cards, self._ranges[1 - seat], len(cards), chance)
        mine = self._ranges[seat].astype(np.float64)
        return float(mine @ values / (mine @ chance))

    def _hand_values(self, seat: int, best: bool) -> np.ndarray:
        """What each hand of `seat` wins, weighted by the chance of the other player's hands."""
        values = np.empty(len(self._cards.cards), np.float32)
        if _library.solver_values(self._problem, seat, best,
                                  np.arange(max(1, self._problem.river_cards)), values):
            raise MemoryError("Not enough memory to measure this situation")
        return values

    def gain(self) -> float:
        """How much both players together could win by changing their play, in chips.

        It is zero for a perfect solution.
        """
        return self.value(0, best=True) + self.value(1, best=True)
