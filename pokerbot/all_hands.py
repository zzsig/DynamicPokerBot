"""Train a strategy with the files of slumbot2019, but with every hand at once.

    python -m pokerbot.all_hands FOLDER --boards 25 --stages 2

The folder needs four files that slumbot2019 prepares: the betting tree and the card groups up to
the turn, with groups for each flop that no other flop uses. `--trained FOLDER` plays the result.

Each round draws one board, and all 1,081 hands of one player learn in every betting situation. That
is far less work than the same number of separate deals, because the sums over the opponent's hands
are shared, 16 situations are worked on side by side, and on the turn and river many hands are of
the same kind. What else makes it fast:

- The players learn in turns, so each one answers what the other has just learned.
- A regret below zero fades, so an action that turns out well is soon used again.
- How a hand ends on this turn and river is luck. Rounds before show how much a strong or weak end
  is worth, so most of this luck is taken out of what the flop and the play before it learn. The
  average stays exactly right, because the same amount is added back for all turns and rivers.
- A group of the turn or river holds hands with different pasts. They count in proportion to how
  often the strategy gets there with them.
- The first boards all have one of 175 flops. So the play before the flop and on the turn and river
  is good early, and then each of the other 1,580 flops begins with what a similar one has learned.

Threads share the tables without waiting for each other, so the result differs a little from run to
run. Below 15,000 boards, the other flops play at random.
"""

import argparse
import ctypes
import mmap
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numpy.random import default_rng  # otherwise it loads on first use, and a Ctrl-C then is lost

from pokerbot.exact import ACTS, FOLDED, SHOWDOWN, Tree, flop_weight
from pokerbot.native import array, check, find_part, open_library, point_to, pointer, whole
from pokerbot.table import STREETS
from pokerbot.trained import (
    GROUPS, MAX_MARGIN, RIVER_GROUPS, SUIT_ORDERS, SUMS, TREE, _board_numbers, _flops, _rename,
    different_boards, latest_stage, read_tree,
)

# These must match _all_hands.c.
LANES = 16
MOST_ACTIONS = 8
CLASSES = 169
FLOP_HANDS = 1176
HANDS = 1081
RIVER_MARGINS = 1950  # different numbers of hands beaten minus hands lost to
BINS = 16
FOLDS, SHOWS, GOES_ON, NEXT_STREET = 1, 2, 4, 8
ALL_IN, ENDED = -1, -2
SPOT = np.dtype([("player", "<i4"), ("count", "<i4"), ("act", "<i4"), ("batch", "<i4")])
ACT = np.dtype([("amount", "<f4", LANES), ("even", "<f4", LANES), ("first", "<i8"),
                ("width", "<i4"), ("kinds", "<i4"), ("child", "<i4"), ("links", "<i4"),
                ("pad", "V40")])
LINK = np.dtype([("from", "<i4", LANES), ("mask", "<i4", LANES), ("to", "<i4", LANES),
                 ("to_mask", "<i4", LANES), ("act", "<i4"), ("spot", "<i4"), ("batch", "<i4"),
                 ("pad", "V52")])
BATCH = np.dtype([("amounts", "<f4", (2, LANES)), ("root", "<i4"), ("kids", "<i4"),
                  ("kid_count", "<i4"), ("links", "<i4"), ("link_count", "<i4"), ("pad", "V44")])
EARLY = np.dtype([("player", "<i4"), ("count", "<i4"), ("first", "<i4"), ("child", "<i4"),
                  ("place", "<i4")])

ROUND = 22_100       # boards until each flop came up as often as it does in real play
FIRST_FLOPS = 175
FIRST_BOARDS = 15_000
KEPT = 5  # on the flop, the averages from these boards then count as much as this many visits
ENDS = "flop_ends.npy"
STATE = "all_hands.state"  # what is needed to go on
FADE = 0.99
LEAST = 0.05
BELOW = 0.9


class _Street(ctypes.Structure):
    _fields_ = [(name, pointer) for name in ("spots", "acts", "batches", "links", "act_links",
                                              "regrets", "played")]
    _fields_ += [(name, whole) for name in ("width", "groups", "spot_count", "batch_count")]


class _Job(ctypes.Structure):
    """Must match `Job` in _all_hands.c."""

    _fields_ = [("street", _Street * 4), ("early", pointer), ("early_count", whole)]
    _fields_ += [(name, pointer) for name in (
        "preflop_groups", "flop_groups", "flop_starts", "turn_groups", "river_groups", "turns",
        "suits", "flops", "ends", "flop_chances", "flop_steps")]
    _fields_ += [(name, ctypes.c_double) for name in ("fade", "least", "below")]


def load_library(path: str | None) -> ctypes.CDLL | None:
    library = open_library(path, "all_hands_job_size", _Job)
    # Parts built before 2027 have the same `_Job`, but not this function.
    if not hasattr(library, "all_hands_number"):
        return None
    job = ctypes.POINTER(_Job)
    library.all_hands_room.argtypes = [job]
    library.all_hands_room.restype = whole
    library.all_hands_run.argtypes = [job, array(np.int32), array(np.float32), whole,
                                      ctypes.POINTER(whole), pointer, pointer, array(np.float64)]
    library.all_hands_run.restype = None
    library.all_hands_ends.argtypes = [array(np.uint8), pointer]
    library.all_hands_ends.restype = None
    library.all_hands_copy.argtypes = [job, ctypes.c_int32, ctypes.c_int32, ctypes.c_float]
    library.all_hands_copy.restype = None
    library.all_hands_number.argtypes = [array(np.uint8), whole, whole, array(np.int32)]
    library.all_hands_number.restype = whole
    return library


_library = load_library(find_part("_all_hands"))


# The betting tree, with similar situations side by side.

def nodes_of(tree: Tree) -> np.ndarray:
    """The betting situations, where those that leave no choice have become what follows them."""
    nodes = tree.rows.copy()
    for i in reversed(range(len(nodes))):  # children come after their parents
        if nodes[i]["kind"] == ACTS and nodes[i]["count"] == 1:
            nodes[i] = nodes[nodes[i]["child"]]
    if nodes["count"].max() > MOST_ACTIONS:
        raise ValueError(f"The betting tree has a situation with {nodes['count'].max()} actions. "
                         f"Training can only handle {MOST_ACTIONS}")
    return nodes


class Way(NamedTuple):
    """A way to a street's first situation, or to the end of the hand."""

    node: int
    act: int = -1  # where it comes from
    spot: int = -1
    lane: int = -1


class Layout:
    """Cuts the betting tree into groups of up to LANES situations of similar shape."""

    def __init__(self, nodes: np.ndarray):
        self.nodes = nodes
        self.streets = []  # from the flop on, a table of each kind for the C part
        self.lanes = []    # for each act there: the node and action in each lane
        ways = self._before_the_flop()
        parents = [ways]
        for street in (1, 2, 3):
            parents = self._street(street, parents)

    def _before_the_flop(self) -> list[Way]:
        order, ends = [0], []  # what follows a situation comes after it, side by side
        rows, width = [], 0
        for node in order:
            row = self.nodes[node]
            if row["kind"] == ACTS and row["street"] == 0:
                rows.append((row["player"], row["count"], width, len(order), -1))
                width += row["count"]
                order += range(row["child"], row["child"] + row["count"])
            else:
                rows.append((0, 0, 0, 0, 0))
                ends.append(node)
        self.early = np.array(rows, dtype=EARLY)
        self.early_nodes = order
        return [Way(node) for node in ends]

    def _size(self, node: int, street: int) -> int:
        """The number of actions in this street from here on."""
        row = self.nodes[node]
        if row["kind"] != ACTS or row["street"] != street:
            return 0
        after = range(row["child"], row["child"] + row["count"])
        return int(row["count"]) + sum(self._size(child, street) for child in after)

    def _kind(self, node: int, street: int) -> int:
        row = self.nodes[node]
        if row["kind"] == FOLDED:
            return FOLDS
        if row["kind"] == SHOWDOWN:
            # What an all-in on the flop is worth depends on luck, like the next street.
            return NEXT_STREET if street == 1 else SHOWS
        return GOES_ON if row["street"] == street else NEXT_STREET

    def _fits(self, small: int, large: int, street: int) -> bool:
        """Whether everything that can follow the first situation can also follow the second."""
        ours, theirs = self.nodes[small], self.nodes[large]
        if ours["kind"] != ACTS:
            return True
        for action in range(ours["count"]):
            pair = ours["child"] + action, theirs["child"] + action
            if action == theirs["count"]:
                return False
            mine, other = (self._kind(node, street) for node in pair)
            if mine != other and {mine, other} != {SHOWS, NEXT_STREET}:
                return False
            if mine == GOES_ON and not self._fits(*pair, street):
                return False
        return True

    def _batches(self, ways: list[Way], street: int) -> list[tuple[int, list[Way]]]:
        """Each with what it starts with: a situation (0), or a hand that ended in one way. A
        situation fits the one in the lane before."""
        batches = []
        for start, kind in ((0, ACTS), (ALL_IN, SHOWDOWN), (ENDED, FOLDED)):
            found = []
            for way in sorted((way for way in ways if self.nodes[way.node]["kind"] == kind),
                              key=lambda way: -self._size(way.node, street)):
                for batch in found:
                    if len(batch) < LANES and self._fits(way.node, batch[-1].node, street):
                        batch.append(way)
                        break
                else:
                    found.append([way])
            batches += [(start, batch) for batch in found]
        return batches

    def _street(self, street: int, parents: list[list[Way]]) -> list[list[Way]]:
        """Lay out a street. `parents` has the ways out of each batch of the street before.
        Returns the same for this one."""
        spots, acts, lanes, links, batches, after = [], [], [], [], [], []
        act_links = {}
        for parent, ways in enumerate(parents):
            some = self._batches(ways, street)
            if street > 1:
                before = self.streets[-1]["batches"][parent]
                before["kids"], before["kid_count"] = len(batches), len(some)
            for start, ways in some:
                batch = np.zeros((), dtype=BATCH)
                batch["root"], batch["links"] = start, len(links)
                out = []
                if start == 0:
                    batch["root"] = self._spot([way.node for way in ways], len(batches), spots,
                                               acts, lanes, out)
                for lane, way in enumerate(ways):
                    row = self.nodes[way.node]
                    if start:
                        batch["amounts"][:, lane] = row["amount"]
                    if start == ENDED:
                        batch["amounts"][row["player"], lane] *= -1
                    if street == 1:
                        here = self.early_nodes.index(way.node)
                        self.early[here]["place"] = LANES * len(batches) + lane
                for act in sorted({way.act for way in ways} - {-1}):
                    act_links.setdefault(act, []).append(len(links))
                    links.append(self._link(act, ways, len(batches)))
                batch["link_count"] = len(links) - batch["links"]
                batches.append(batch)
                after.append(out)
        acts = np.array(acts, dtype=ACT)
        # Wide acts come first in the tables, so that their rows begin where the memory's do.
        order = np.argsort(-acts["width"], kind="stable")
        acts["first"][order] = np.cumsum([0, *acts["width"][order][:-1]])
        if street > 1:
            flat = []
            for act, numbers in act_links.items():
                self.streets[-1]["acts"][act]["child"] = len(flat)
                self.streets[-1]["acts"][act]["links"] = len(numbers)
                flat += numbers
            self.streets[-1]["act_links"] = np.array(flat, dtype=np.int32)
        self.streets.append({
            "spots": np.array(spots, dtype=SPOT), "acts": acts,
            "batches": np.array(batches, dtype=BATCH), "links": np.array(links, dtype=LINK),
            "act_links": np.zeros(0, dtype=np.int32)})
        self.lanes.append(lanes)
        return after

    @staticmethod
    def _link(act: int, ways: list[Way], batch: int) -> np.ndarray:
        link = np.zeros((), dtype=LINK)
        link["act"], link["batch"] = act, batch
        for lane, way in enumerate(ways):
            if way.act == act:
                link["spot"] = way.spot
                link["from"][lane], link["mask"][lane] = way.lane, -1
                link["to"][way.lane], link["to_mask"][way.lane] = lane, -1
        return link

    def _spot(self, nodes: list, batch: int, spots: list, acts: list, lanes: list,
              out: list[Way]) -> int:
        """Put situations side by side, and what follows them in this street. `nodes` has one for
        each lane, or None. The ways to the next street are added to `out`."""
        there = [self.nodes[node] for node in nodes if node is not None]
        player, count = there[0]["player"], max(row["count"] for row in there)
        street = there[0]["street"]
        me, first = len(spots), len(acts)
        spots.append((player, count, first, batch))
        acts += [np.zeros((), dtype=ACT) for _ in range(count)]
        lanes += [[] for _ in range(count)]
        for action in range(count):
            act, follow = acts[first + action], [None] * LANES
            for lane, node in enumerate(nodes):
                if node is None or self.nodes[node]["count"] <= action:
                    continue
                child = int(self.nodes[node]["child"]) + action
                kind = self._kind(child, street)
                act["kinds"] |= kind
                act["even"][lane] = 1 / self.nodes[node]["count"]
                act["width"] = lane + 1
                lanes[first + action].append((node, action))
                if kind in (FOLDS, SHOWS):
                    act["amount"][lane] = self.nodes[child]["amount"]
                elif kind == NEXT_STREET:
                    out.append(Way(child, first + action, me, lane))
                else:
                    follow[lane] = child
            if act["kinds"] == GOES_ON:
                act["child"] = self._spot(follow, batch, spots, acts, lanes, out)
        return me


# Tables.

def _memory(count: int, dtype: str) -> np.ndarray:
    """An empty table, in large memory pages if the system has them."""
    size = count * np.dtype(dtype).itemsize
    if not hasattr(mmap, "MADV_HUGEPAGE"):
        return np.zeros(count, dtype=dtype)
    # Linux gives large pages only to memory that is not shared with other processes.
    pages = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    pages.madvise(mmap.MADV_HUGEPAGE)
    return np.frombuffer(pages, dtype=dtype)


def _aligned(table: np.ndarray) -> np.ndarray:
    """A copy that begins where the processor's wide registers can read it."""
    raw = np.zeros(table.nbytes + 64, dtype=np.uint8)
    start = -raw.ctypes.data % 64
    copy = raw[start:start + table.nbytes].view(table.dtype).reshape(table.shape)
    copy[...] = table
    return copy


def turn_table() -> np.ndarray:
    """For a flop's number and a turn card: 32 times the board's number, plus the suit change that
    turns these cards into that board."""
    numbers = _board_numbers("turn")
    table = np.zeros((len(_flops()), 52), dtype=np.uint32)
    for flop, (board, same) in enumerate(_flops()):
        for card in set(range(52)) - set(board):
            suits = min(same, key=lambda suits: _rename(card, suits))
            number = numbers[*board, _rename(card, suits)]
            table[flop, card] = number << 5 | SUIT_ORDERS.index(suits)
    return table


def river_groups(folder: Path) -> np.ndarray:
    """The river group for each number of hands beaten minus hands lost to, plus MAX_MARGIN.

    A folder without them gets slumbot2019's, which are numbered as they first come up when going
    through every board and hand in order. That takes about 20 seconds.
    """
    path = folder / RIVER_GROUPS
    if not path.exists():
        groups, known = np.full(2 * MAX_MARGIN + 1, -1, dtype=np.int32), 0
        boards = different_boards("river")
        while known < RIVER_MARGINS:
            some = np.array(list(islice(boards, 20_000)), dtype=np.uint8)
            known = _library.all_hands_number(some, len(some), known, groups)
        np.save(path, groups)
    groups = np.load(path)
    if (groups >= 0).sum() < RIVER_MARGINS:
        raise ValueError(f"{RIVER_GROUPS} has no group for some hands")
    return np.maximum(groups, 0).astype(np.uint16)


# Luck.

def flop_ends(folder: Path) -> np.ndarray:
    """For each flop, hand and step of strength: on how many of the 1,081 turns and rivers the hand
    ends in that step. The steps are equal parts of the hands beaten minus hands lost to. This takes
    half a minute, so the folder keeps it."""
    path = folder / ENDS
    if not path.exists():
        flops = np.array([flop for flop, _ in _flops()], dtype=np.uint8)
        table = np.zeros((len(flops), FLOP_HANDS, BINS), dtype=np.uint16)
        with ThreadPoolExecutor(os.cpu_count()) as pool:
            list(pool.map(lambda flop, ends: _library.all_hands_ends(flop, ends.ctypes.data),
                          flops, table))
        part = path.with_name(path.name + ".part")
        with open(part, "wb") as file:
            np.save(file, table)
        part.replace(path)
    return np.load(path)


def flop_steps(ends: np.ndarray, preflop: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Which of BINS equally common steps of strength each hand is in on each flop, by its average
    end, and how often each class of starting hands gets each step."""
    average = ends @ np.arange(BINS)
    borders = np.quantile(average, np.arange(1, BINS) / BINS)
    steps = np.searchsorted(borders, average).astype(np.uint8)
    chances = np.zeros((CLASSES, BINS))
    high, low = np.tril_indices(49, -1)  # the hands of a flop in order, as places in its deck
    for number, (flop, _) in enumerate(_flops()):
        deck = np.setdiff1d(np.arange(52), flop)
        classes = preflop[deck[high] * (deck[high] - 1) // 2 + deck[low]]
        np.add.at(chances, (classes, steps[number]), flop_weight(number))
    return steps, (chances / chances.sum(axis=1, keepdims=True)).astype(np.float32)


# Similar flops.

def similar_flops(some: np.ndarray) -> np.ndarray:
    """For each flop, the one among `some` that is most like it: if possible with as many different
    suits and ranks, and then with ranks close to its own, above all the highest."""
    flops = np.array([flop for flop, _ in _flops()])
    ranks = np.sort(flops // 4, axis=1)[:, ::-1]
    apart = np.abs(ranks[:, None] - ranks[some]) @ np.array([1.5, 1, 0.7])
    for cards in (flops % 4, ranks):
        different = np.array([len(set(row)) for row in cards.tolist()])
        apart += 20 * (different[:, None] != different[some])
    similar = some[apart.argmin(axis=1)]
    similar[some] = some
    return similar


# Training.

def weight(numbers: np.ndarray) -> np.ndarray:
    """How much boards count in the averages. Later ones count much more, because the strategy was
    better by then."""
    return numbers ** 3


class Training:
    """A strategy in training, with everything from its folder in memory."""

    def __init__(self, folder: Path | str, workers: int = 1, seed: int = 1):
        check(_library)
        self.folder, self.workers, self.seed = Path(folder), workers, seed
        root, self._widths = read_tree((self.folder / TREE).read_bytes())
        self.layout = Layout(nodes_of(Tree(root)))
        preflop, flop, turn = (np.fromfile(self.folder / name, dtype=dtype)
                               for name, dtype in zip(GROUPS, ("<u2", "<i4", "<u2")))
        river = river_groups(self.folder)
        by_flop = flop.reshape(-1, FLOP_HANDS)
        starts = np.concatenate(([0], by_flop.max(axis=1) + 1)).astype(np.int32)
        if preflop.max() + 1 != CLASSES or (by_flop.min(axis=1) != starts[:-1]).any():
            raise ValueError("Training with all hands needs the 169 starting hands apart, and card "
                             "groups for each flop that no other flop uses")
        self.groups = [CLASSES, int(starts[-1]), int(turn.max()) + 1, int(river.max()) + 1]
        flops = np.array([flop for flop, _ in _flops()], dtype=np.uint8)
        self._decks = np.array([np.setdiff1d(np.arange(52), flop) for flop in flops])
        self._weights = np.array([flop_weight(number) for number in range(len(flops))])
        # Similar flops are close to each other in the list, so these are of all kinds.
        places = (np.arange(FIRST_FLOPS) + 0.5) * ROUND / FIRST_FLOPS
        self.first_flops = np.searchsorted(np.cumsum(self._weights), places, side="right")
        ends = flop_ends(self.folder)
        steps, chances = flop_steps(ends, preflop)
        # The arrays have to stay in memory as long as the C part uses them.
        self._arrays = {
            "early": self.layout.early, "preflop_groups": preflop, "flop_groups": flop,
            "flop_starts": starts, "turn_groups": turn, "river_groups": river,
            "turns": turn_table(), "suits": np.array(SUIT_ORDERS, dtype=np.uint8),
            "flops": flops, "ends": ends,
            "flop_steps": steps, "flop_chances": chances,
        }
        self.job = _Job(early_count=len(self.layout.early), fade=FADE, least=LEAST, below=BELOW,
                        **point_to(self._arrays))
        self.regrets, self.played = [], []  # by street
        for number, (street, groups) in enumerate(zip(self.job.street, self.groups)):
            street.groups = groups
            if number:
                tables = self.layout.streets[number - 1]
                for name, table in tables.items():
                    tables[name] = _aligned(table)
                    setattr(street, name, tables[name].ctypes.data)
                street.spot_count, street.batch_count = len(tables["spots"]), len(tables["batches"])
                street.width = int(tables["acts"]["width"].sum())
            else:
                street.width = int(self.layout.early["count"].sum())
            for name in ("regrets", "played"):
                table = _memory(street.width * groups, "<f4")
                getattr(self, name).append(table)
                setattr(street, name, table.ctypes.data)
        batches = self.job.street[1].batch_count + self.job.street[2].batch_count
        self.luck = [_aligned(np.zeros((2 * batches, 2, BINS, LANES), dtype="<f4"))
                     for _ in range(workers)]
        self._space = [_memory(_library.all_hands_room(ctypes.byref(self.job)) + 64, "u1")
                       for _ in range(workers)]
        self.boards = 0
        self.stage = -1
        self._load()

    @property
    def size(self) -> int:
        """Bytes of the tables that training fills."""
        return sum(table.nbytes for table in self.regrets + self.played)

    def draw(self, first: int, count: int) -> tuple[np.ndarray, np.ndarray]:
        """The boards from number `first` on, each with the player who learns, and how often each
        one's flop had come up by then. This starts again after FIRST_BOARDS.

        Before that, each round has all of the first flops once. After it, a round has 22,100
        boards, and every flop comes up as often as it does in real play. In 49 visits of a flop,
        every turn card comes up once, and the players learn there in turns."""
        end, parts = first + count, []
        if first < FIRST_BOARDS:
            weights = np.bincount(self.first_flops, minlength=len(self._weights))
            parts.append(self._rounds(0, weights, first, min(end, FIRST_BOARDS)))
        if end > FIRST_BOARDS:
            parts.append(self._rounds(1, self._weights, max(first - FIRST_BOARDS, 0),
                                      end - FIRST_BOARDS))
        boards, visits = (np.concatenate(part) for part in zip(*parts))
        return boards.astype(np.int32), visits

    def _rounds(self, part: int, weights: np.ndarray, first: int,
                end: int) -> tuple[np.ndarray, np.ndarray]:
        """The boards from `first` to `end` of a part of the training. In each round, a flop comes
        up as often as its weight says."""
        size = weights.sum()
        flops = np.repeat(np.arange(len(weights)), weights)
        copies = np.arange(size) - np.repeat(np.cumsum(weights) - weights, weights)
        rng = default_rng((self.seed, part, 0))
        begin = rng.integers(49, size=len(weights))
        step = rng.choice([step for step in range(49) if step % 7], len(weights))
        boards, visits = [], []
        for number in range(first // size, (end - 1) // size + 1):
            rng = default_rng((self.seed, part, 1, number))
            here = rng.permutation(flops)
            visit = np.empty(size, dtype=np.int64)
            visit[np.argsort(here, kind="stable")] = copies
            visit += number * weights[here]
            turn = (begin[here] + step[here] * visit) % 49
            river = (turn + rng.integers(1, 49, size)) % 49
            boards.append(np.stack([here, self._decks[here, turn], self._decks[here, river],
                                    (begin[here] + visit) % 2], 1))
            visits.append(visit + 1)
        there = slice(first % size, first % size + end - first)
        return np.concatenate(boards)[there], np.concatenate(visits)[there]

    def run(self, count: int) -> None:
        """Train on more boards."""
        first = min(max(FIRST_BOARDS - self.boards, 0), count)
        if first:
            self._run(first)
            if self.boards == FIRST_BOARDS:
                self.copy_flops()
        if count > first:
            self._run(count - first)

    def copy_flops(self) -> None:
        """Let every other flop begin with what a similar one of the first flops has learned. Its
        play still changes, so the averages only count as much as KEPT visits."""
        def copy(flop: int) -> None:
            _library.all_hands_copy(ctypes.byref(self.job), similar[flop], flop, share)

        kept, learned = (weight(np.arange(1, visits + 1)).sum()
                         for visits in (KEPT, FIRST_BOARDS / FIRST_FLOPS))
        share = min(1, kept / learned)
        similar = similar_flops(self.first_flops).tolist()
        others = np.setdiff1d(np.arange(len(similar)), self.first_flops)
        with ThreadPoolExecutor(self.workers) as pool:
            list(pool.map(copy, others.tolist()))
            list(pool.map(copy, self.first_flops.tolist()))  # only for their averages

    def _run(self, count: int) -> None:
        boards, visits = self.draw(self.boards, count)
        # On the flop, how much a board counts goes by the visits of each flop.
        numbers = np.arange(self.boards + 1, self.boards + count + 1) / 1000
        weights = weight(np.stack([numbers, visits, numbers, numbers], 1)).astype("<f4")
        done = ctypes.c_int64(0)

        def work(number: int) -> None:
            space = self._space[number].ctypes.data
            _library.all_hands_run(ctypes.byref(self.job), boards, weights, count,
                                   ctypes.byref(done), self.luck[number].ctypes.data,
                                   space + -space % 64, np.zeros(2))

        with ThreadPoolExecutor(self.workers) as pool:
            try:
                list(pool.map(work, range(self.workers)))
            finally:
                done.value = count  # after Ctrl-C, the threads end soon
        self.boards += count

    # Files.

    def _rows(self, table: np.ndarray, street: int, player: int):
        """The parts of a table that belong to a player's situations: the first action of each in
        the strategy files, and the numbers by group and action."""
        nodes, groups = self.layout.nodes, self.groups[street]
        if street == 0:
            for node, early in zip(self.layout.early_nodes, self.layout.early):
                if early["count"] and early["player"] == player:
                    rows = table[early["first"] * groups:][:early["count"] * groups]
                    yield int(nodes[node]["slot"]), rows.reshape(-1, groups).T
            return
        layout = self.layout.streets[street - 1]
        starts = self._arrays["flop_starts"] if street == 1 else [0, groups]
        width = self.job.street[street].width
        for spot in layout["spots"]:
            if spot["player"] != player:
                continue
            acts = []
            for act in layout["acts"][spot["act"]:spot["act"] + spot["count"]]:
                parts = []
                for start, end in zip(starts, starts[1:]):
                    first = start * width + act["first"] * (end - start)
                    parts.append(table[first:first + act["width"] * (end - start)])
                acts.append(np.concatenate(parts).reshape(groups, act["width"]))
            for lane, (node, _) in enumerate(self.layout.lanes[street - 1][spot["act"]]):
                count = nodes[node]["count"]
                yield int(nodes[node]["slot"]), np.stack([act[:, lane] for act in acts[:count]], 1)

    def averages(self, street: int, player: int) -> np.ndarray:
        """How often each group took each action, as in the strategy files: whole numbers, here
        with a million for the most frequent action."""
        groups = self.groups[street]
        result = np.zeros(self._widths[STREETS[street], player] * groups, dtype="<i4")
        for first, rows in self._rows(self.played[street], street, player):
            most = rows.max(axis=1, keepdims=True)
            shares = np.divide(rows, most, out=np.zeros_like(rows), where=most > 0)
            result[first * groups:][:rows.size] = np.rint(shares * 1e6).ravel()
        return result

    def save(self) -> None:
        """Write the strategy so far as a new stage, and what is needed to go on. The files get
        their names only when all of them are complete."""
        done = []
        for street in range(4):
            for player in range(2):
                path = self.folder / SUMS.format(street=street, stage=self.stage + 1, player=player)
                done.append(path.with_name(path.name + ".part"))
                self.averages(street, player).tofile(done[-1])
        done.append(self.folder / (STATE + ".part"))
        with open(done[-1], "wb") as file:
            for table in self._state(np.array([self.boards, self.stage + 1])):
                table.tofile(file)
        for part in done:
            part.replace(part.with_suffix(""))
        self.stage += 1

    def _state(self, numbers: np.ndarray) -> list[np.ndarray]:
        return [numbers, *self.regrets, *self.played, self.luck[0]]

    def _load(self) -> None:
        path = self.folder / STATE
        if not path.exists():
            try:
                latest_stage(self.folder)
            except FileNotFoundError:
                return  # nothing is trained yet
            raise ValueError(f"{self.folder} has a strategy that was trained in another way. Use a "
                             "copy of the folder without it")
        numbers = np.zeros(2, dtype=np.int64)
        tables = self._state(numbers)
        if path.stat().st_size != sum(table.nbytes for table in tables):
            raise ValueError(f"{STATE} does not match the betting tree and card groups")
        with open(path, "rb", buffering=0) as file:
            for table in tables:
                left = memoryview(table).cast("B")
                while left:
                    left = left[file.readinto(left[:1 << 28]):]
        self.boards, self.stage = numbers.tolist()
        for luck in self.luck[1:]:
            luck[:] = self.luck[0]


def main():
    parser = argparse.ArgumentParser(
        prog="pokerbot.all_hands", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, help="a folder with slumbot2019's files")
    parser.add_argument("--boards", type=float, default=25, metavar="THOUSANDS",
                        help="thousands of boards in each stage (default: 25)")
    parser.add_argument("--stages", type=int, default=1,
                        help="how many stages to train, each saved in new files")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    if args.boards <= 0 or min(args.stages, args.workers) < 1:
        parser.error("--boards, --stages and --workers must be above zero")
    training = Training(args.folder, args.workers)
    print(f"The tables take {training.size / 1e9:.1f} GB of memory. On disk, each stage takes half "
          "of that, and the state of the last stage all of it.", flush=True)
    for _ in range(args.stages):
        begin, count = time.perf_counter(), max(1, round(args.boards * 1000))
        training.run(count)
        seconds = time.perf_counter() - begin
        training.save()
        print(f"Stage {training.stage}: {training.boards:,} boards in all, {count:,} of them now "
              f"in {seconds:,.0f} s.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, MemoryError, RuntimeError, ValueError) as error:
        sys.exit(str(error))
    except KeyboardInterrupt:
        sys.exit("Stopped. The last saved stage is complete.")
