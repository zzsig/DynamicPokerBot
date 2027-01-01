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
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from pokerbot.game.suits import SUIT_ORDERS, different_flops
from pokerbot.game.table import STREETS
from pokerbot.shared.native import point_to
from pokerbot.strategies.betting_tree import read_tree
from pokerbot.strategies.trained import GROUPS, SUMS, TREE, latest_stage
from pokerbot.training.board_order import BoardOrder, weight
from pokerbot.training.board_tables import (
    flop_ends, flop_steps, river_groups, similar_flops, turn_table,
)
from pokerbot.training.c_trainer import BINS, CLASSES, FLOP_HANDS, LANES, Job, c_functions
from pokerbot.training.layout import Layout, nodes_of
from pokerbot.training.tree import Tree

KEPT = 5  # on the flop, the averages from these boards then count as much as this many visits
STATE = "all_hands.state"  # what is needed to go on
FADE = 0.99   # what is left after each round of what was learned about luck
LEAST = 0.05  # how much hands count in a group that the strategy never gets to
BELOW = 0.9   # what is left of a regret below zero after each update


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


def read_tables(folder: Path) -> dict[str, np.ndarray]:
    """The card groups in the folder, and what else the C part has to know about the boards."""
    preflop, flop, turn = (np.fromfile(folder / name, dtype=dtype)
                           for name, dtype in zip(GROUPS, ("<u2", "<i4", "<u2")))
    river = river_groups(folder)
    by_flop = flop.reshape(-1, FLOP_HANDS)
    starts = np.concatenate(([0], by_flop.max(axis=1) + 1)).astype(np.int32)
    if preflop.max() + 1 != CLASSES or (by_flop.min(axis=1) != starts[:-1]).any():
        raise ValueError("Training with all hands needs the 169 starting hands apart, and card "
                         "groups for each flop that no other flop uses")
    ends = flop_ends(folder)
    steps, chances = flop_steps(ends, preflop)
    return {"preflop_groups": preflop, "flop_groups": flop, "flop_starts": starts,
            "turn_groups": turn, "river_groups": river, "turns": turn_table(),
            "suits": np.array(SUIT_ORDERS, dtype=np.uint8),
            "flops": np.array([flop for flop, _ in different_flops()], dtype=np.uint8),
            "ends": ends, "flop_steps": steps, "flop_chances": chances}


class Training:
    """A strategy in training, with everything from its folder in memory."""

    def __init__(self, folder: Path | str, workers: int = 1, seed: int = 1):
        self.folder, self.workers = Path(folder), workers
        self.order = BoardOrder(seed)
        room = c_functions().all_hands_room
        root, self._widths = read_tree((self.folder / TREE).read_bytes())
        self.layout = Layout(nodes_of(Tree(root)))
        # The arrays have to stay in memory as long as the C part uses them.
        self._arrays = {"early": self.layout.early, **read_tables(self.folder)}
        turn, river = self._arrays["turn_groups"], self._arrays["river_groups"]
        self.groups = [CLASSES, int(self._arrays["flop_starts"][-1]), int(turn.max()) + 1,
                       int(river.max()) + 1]
        self.job = Job(early_count=len(self.layout.early), fade=FADE, least=LEAST, below=BELOW,
                       **point_to(self._arrays))
        self.regrets, self.played = [], []  # by street
        for street in range(4):
            self._make_tables(street)
        batches = self.job.street[1].batch_count + self.job.street[2].batch_count
        self.luck = [_aligned(np.zeros((2 * batches, 2, BINS, LANES), dtype="<f4"))
                     for _ in range(workers)]
        self._space = [_memory(room(ctypes.byref(self.job)) + 64, "u1") for _ in range(workers)]
        self.boards = 0
        self.stage = -1
        self._load()

    def _make_tables(self, number: int) -> None:
        """Hand the betting of a street to the C part, with empty tables for what it learns."""
        street = self.job.street[number]
        street.groups = self.groups[number]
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
            table = _memory(street.width * street.groups, "<f4")
            getattr(self, name).append(table)
            setattr(street, name, table.ctypes.data)

    @property
    def size(self) -> int:
        """Bytes of the tables that training fills."""
        return sum(table.nbytes for table in self.regrets + self.played)

    def run(self, count: int) -> None:
        """Train on more boards."""
        first = min(max(self.order.first_boards - self.boards, 0), count)
        if first:
            self._run(first)
            if self.boards == self.order.first_boards:
                self.copy_flops()
        if count > first:
            self._run(count - first)

    def copy_flops(self) -> None:
        """Let every other flop begin with what a similar one of the first flops has learned. Its
        play still changes, so the averages only count as much as KEPT visits."""
        def copy(flop: int) -> None:
            c_functions().all_hands_copy(ctypes.byref(self.job), similar[flop], flop, share)

        first = self.order.first_flops
        kept, learned = (weight(np.arange(1, visits + 1)).sum()
                         for visits in (KEPT, self.order.first_boards / len(first)))
        share = min(1, kept / learned)
        similar = similar_flops(first).tolist()
        others = np.setdiff1d(np.arange(len(similar)), first)
        with ThreadPoolExecutor(self.workers) as pool:
            list(pool.map(copy, others.tolist()))
            list(pool.map(copy, first.tolist()))  # only for their averages

    def _run(self, count: int) -> None:
        boards, visits = self.order.draw(self.boards, count)
        # On the flop, how much a board counts goes by the visits of each flop.
        numbers = np.arange(self.boards + 1, self.boards + count + 1) / 1000
        weights = weight(np.stack([numbers, visits, numbers, numbers], 1)).astype("<f4")
        done = ctypes.c_int64(0)

        def work(number: int) -> None:
            space = self._space[number].ctypes.data
            c_functions().all_hands_run(ctypes.byref(self.job), boards, weights, count,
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
        layout, lanes = self.layout.streets[street - 1], self.layout.lanes[street - 1]
        for spot in layout["spots"]:
            if spot["player"] != player:
                continue
            first = spot["act"]
            acts = [self._act_rows(table, street, act)
                    for act in layout["acts"][first:first + spot["count"]]]
            for lane, (node, _) in enumerate(lanes[first]):
                count = nodes[node]["count"]
                yield int(nodes[node]["slot"]), np.stack([act[:, lane] for act in acts[:count]], 1)

    def _act_rows(self, table: np.ndarray, street: int, act: np.void) -> np.ndarray:
        """The numbers of an act by group and lane. On the flop, the table has one part for each
        flop, with the groups of that flop."""
        groups, width = self.groups[street], self.job.street[street].width
        starts = self._arrays["flop_starts"] if street == 1 else [0, groups]
        parts = []
        for start, end in zip(starts, starts[1:]):
            first = start * width + act["first"] * (end - start)
            parts.append(table[first:first + act["width"] * (end - start)])
        return np.concatenate(parts).reshape(groups, act["width"])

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
