"""Train a strategy with the rules and files of slumbot2019, but several times faster.

    python -m pokerbot.train FOLDER --deals 500 --stages 3

This does the work of the trainer's `run_tcfr` with quantized regrets. Each deal is played once for
each player, with fixed answers from the other one, and every action's regret is how much worse it
did than the best one. Training goes on from the last stage in the folder, also from one that
`run_tcfr` saved, and `--trained FOLDER` plays the result.

Three things make it faster. Many deals are worked on side by side, so that the processor waits
less for memory. The tables use large memory pages where the system has them. And hands that are
equally strong on the river are found with a table of 26 MB instead of a file of 5.5 GB, which also
saves the slowest step of preparing a folder.

The folder needs four files that slumbot2019 prepares: the betting tree and the card groups up to
the turn. Threads share the tables without waiting for each other, so an update is lost now and
then, as in the original. The result therefore differs a little from run to run.
"""

import argparse
import ctypes
import math
import mmap
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

import numpy as np

from pokerbot.exact import ACTS, Tree, find_part, open_library
from pokerbot.table import STREETS
from pokerbot.trained import (
    GROUPS, MAX_MARGIN, RIVER_GROUPS, SUIT_ORDERS, SUMS, TREE, _board_numbers, _flops, _rename,
    different_boards, latest_stage, read_tree,
)

REGRETS = "regrets.x.0.0.{street}.{stage}.p{player}.{kind}"
KINDS = (("i", "<u4"), ("c", "<u1"), ("s", "<u2"), ("s", "<u2"))  # by street
MOST_ACTIONS = 8  # must match _train.c and _all_hands.c
SIDE_BY_SIDE = 32
PIECE = 320_000  # deals between checks for Ctrl-C: whole cycles of the kinds of deal in _train.c

# Must match `Node` in _train.c.
NODE = np.dtype([("first", "<i8"), ("child", "<i4"), ("amount", "<i4"), ("kind", "u1"),
                 ("street", "u1"), ("player", "u1"), ("count", "u1")], align=True)

_pointer, _whole = ctypes.c_void_p, ctypes.c_int64


class _Job(ctypes.Structure):
    """Must match `Job` in _train.c."""

    _fields_ = [
        ("nodes", _pointer), ("most_visits", _whole), ("side_by_side", _whole),
        ("regrets", _pointer * 4 * 2), ("played", _pointer * 4 * 2),
        ("preflop_groups", _pointer), ("turn_groups", _pointer), ("river_groups", _pointer),
        ("flop_groups", _pointer), ("flops", _pointer), ("turns", _pointer), ("suits", _pointer),
        ("byte_amounts", _pointer), ("short_amounts", _pointer), ("byte_below", _pointer),
    ]


def load_library(path: str | None) -> ctypes.CDLL | None:
    library = open_library(path, "train_job_size", _Job)
    if library is None:
        return None
    job, seed = ctypes.POINTER(_Job), ctypes.c_uint64
    library.train_river_size.restype = _whole
    library.train_river_margins.argtypes = [np.ctypeslib.ndpointer(np.uint16)]
    library.train_river_margins.restype = None
    library.train_number_rivers.argtypes = [
        np.ctypeslib.ndpointer(np.uint16), np.ctypeslib.ndpointer(np.uint8), _whole, _whole,
        np.ctypeslib.ndpointer(np.int32)]
    library.train_number_rivers.restype = _whole
    library.train_run.argtypes = [job, seed, _whole]
    library.train_run.restype = _whole
    library.train_cards.argtypes = [seed, _whole, np.ctypeslib.ndpointer(np.uint8)]
    library.train_cards.restype = None
    library.train_look_up.argtypes = [job, np.ctypeslib.ndpointer(np.uint8),
                                      np.ctypeslib.ndpointer(np.int32)]
    library.train_look_up.restype = _whole
    library.train_store.argtypes = [job, seed, _whole, _whole]
    library.train_store.restype = _whole
    return library


_library = load_library(find_part("pokerbot._train"))


# Tables.

def nodes_of(tree: Tree) -> np.ndarray:
    """The betting situations for the C part, without those that leave no choice."""
    nodes = np.zeros(len(tree.rows), dtype=NODE)
    for name, source in (("kind", "kind"), ("street", "street"), ("player", "player"),
                         ("count", "count"), ("first", "slot"), ("child", "child"),
                         ("amount", "amount")):
        nodes[name] = tree.rows[source]
    for i in reversed(range(len(nodes))):  # children come after their parents
        if nodes[i]["kind"] == ACTS and nodes[i]["count"] == 1:
            nodes[i] = nodes[nodes[i]["child"]]
    if nodes["count"].max() > MOST_ACTIONS:
        raise ValueError(f"The betting tree has a situation with {nodes['count'].max()} actions. "
                         f"Training can only handle {MOST_ACTIONS}")
    return nodes


def most_visits(nodes: np.ndarray) -> int:
    """The most situations that one deal can take one player to: any number of their own actions,
    but one of the other player's."""
    most = np.zeros((2, len(nodes)), dtype=np.int64)
    for i in reversed(range(len(nodes))):
        node = nodes[i]
        if node["kind"] == ACTS:
            after = most[:, node["child"]:node["child"] + node["count"]]
            for me in range(2):
                together = np.sum if node["player"] == me else np.max
                most[me, i] = 1 + together(after[me])
    return int(most[:, 0].max())


def flop_table() -> np.ndarray:
    """For three cards from high to low: 32 times the flop's number, plus the suit change that
    turns them into that flop."""
    table = np.zeros((52, 52, 52), dtype=np.uint32)
    for number, (flop, _) in enumerate(_flops()):
        for order, suits in enumerate(SUIT_ORDERS):
            back = [suits.index(suit) for suit in range(4)]
            ours = sorted((_rename(card, back) for card in flop), reverse=True)
            table[*ours] = number << 5 | order
    return table


def turn_table() -> np.ndarray:
    """The same for a flop's number and the turn card."""
    numbers = _board_numbers("turn")
    table = np.zeros((len(_flops()), 52), dtype=np.uint32)
    for flop, (board, same) in enumerate(_flops()):
        for card in set(range(52)) - set(board):
            suits = min(same, key=lambda suits: _rename(card, suits))
            number = numbers[*board, _rename(card, suits)]
            table[flop, card] = number << 5 | SUIT_ORDERS.index(suits)
    return table


def number_rivers(table: np.ndarray) -> np.ndarray:
    """slumbot2019's number for each river group. It numbers them as they first come up when it goes
    through every board and hand in order."""
    groups = np.full(2 * MAX_MARGIN + 1, -1, dtype=np.int32)
    wanted = len(np.unique(table)) - 1  # without the mark for unused places
    boards, known = different_boards("river"), 0
    while known < wanted:
        some = np.array(list(islice(boards, 20_000)), dtype=np.uint8)
        known = _library.train_number_rivers(table, some, len(some), known, groups)
    return groups


def river_table(folder: Path) -> np.ndarray:
    """The river group for each kind of board and hand, in the order of _train.c.

    A group is a number of hands beaten minus hands lost to. The folder gets a list of the
    groups if it has none, the same one that `pokerbot.trained` makes from slumbot2019's file.
    """
    table = np.full(_library.train_river_size(), 2 * MAX_MARGIN + 1, dtype=np.uint16)
    _library.train_river_margins(table)
    if (folder / RIVER_GROUPS).exists():
        groups = np.load(folder / RIVER_GROUPS)
    else:
        groups = number_rivers(table)
        np.save(folder / RIVER_GROUPS, groups)
    if (groups[table[table <= 2 * MAX_MARGIN]] < 0).any():
        raise ValueError(f"{RIVER_GROUPS} has no group for some hands")
    return np.concatenate((groups, [0])).astype(np.uint16)[table]


def stored_amounts() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The regrets that one byte and two bytes stand for in the trainer's files, and for each
    amount up to the largest one, the last byte that is not above it."""
    steps = [1] * 50
    for step in (2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 25, 30, 40, 50, 75, 100, 150, 200, 300):
        steps += [step] * 10
    steps += [500] * 5
    byte = np.cumsum([0, *steps], dtype=np.uint32)
    code = np.arange(1 << 16)
    short = np.select([code < 32768, code < 40961, code < 49154, code < 57347],
                      [code, 32768 + 2 * (code - 32768), 49153 + 4 * (code - 40961),
                       81920 + 8 * (code - 49154)], 147456 + 16 * (code - 57347)).astype(np.uint32)
    below = np.searchsorted(byte, np.arange(byte[-1] + 1), "right") - 1
    return byte, short, below.astype(np.uint8)


def _memory(count: int, dtype: str) -> np.ndarray:
    """An empty table, in large memory pages if the system has them."""
    size = count * np.dtype(dtype).itemsize
    if not hasattr(mmap, "MADV_HUGEPAGE"):
        return np.zeros(count, dtype=dtype)
    # Linux gives large pages only to memory that is not shared with other processes.
    pages = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    pages.madvise(mmap.MADV_HUGEPAGE)
    return np.frombuffer(pages, dtype=dtype)


# Training.

class Training:
    """A strategy in training, with everything from its folder in memory."""

    def __init__(self, folder: Path | str):
        if _library is None:
            raise RuntimeError("The C part of pokerbot is missing. Install a C compiler, then run "
                               "`pip install -e .` again")
        self.folder = Path(folder)
        root, widths = read_tree((self.folder / TREE).read_bytes())
        groups = [np.fromfile(self.folder / name, dtype=dtype)
                  for name, dtype in zip(GROUPS, ("<u2", "<i4", "<u2"))]
        groups.append(river_table(self.folder))
        hands = [int(part.max()) + 1 for part in groups]
        nodes = nodes_of(Tree(root))
        self.regrets, self.played = {}, {}
        for (street, player), width in widths.items():
            number = STREETS.index(street)
            here = ((nodes["kind"] == ACTS) & (nodes["street"] == number)
                    & (nodes["player"] == player))
            nodes["first"][here] *= hands[number]
            size = width * hands[number]
            self.regrets[number, player] = _memory(size, KINDS[number][1])
            self.played[number, player] = _memory(size, "<i4")
        byte, short, below = stored_amounts()
        # The arrays have to stay in memory as long as the C part uses them.
        self._arrays = {
            "nodes": nodes, "preflop_groups": groups[0], "flop_groups": groups[1],
            "turn_groups": groups[2], "river_groups": groups[3], "flops": flop_table(),
            "turns": turn_table(), "suits": np.array(SUIT_ORDERS, dtype=np.uint8),
            "byte_amounts": byte, "short_amounts": short, "byte_below": below,
        }
        self.job = _Job(most_visits=most_visits(nodes), side_by_side=SIDE_BY_SIDE,
                        **{name: array.ctypes.data for name, array in self._arrays.items()})
        for name in ("regrets", "played"):
            for (street, player), table in getattr(self, name).items():
                getattr(self.job, name)[player][street] = table.ctypes.data
        try:
            self.stage = latest_stage(self.folder)
        except FileNotFoundError:
            self.stage = -1  # nothing is trained yet
        else:
            for path, table in self._files(self.stage):
                self._load(path, table)

    @property
    def size(self) -> int:
        """Bytes of the tables that training fills."""
        return sum(table.nbytes for _, table in self._files(0))

    def _files(self, stage: int):
        for (street, player), table in self.regrets.items():
            name = REGRETS.format(street=street, stage=stage, player=player, kind=KINDS[street][0])
            yield self.folder / name, table
        for (street, player), table in self.played.items():
            yield self.folder / SUMS.format(street=street, stage=stage, player=player), table

    @staticmethod
    def _load(path: Path, table: np.ndarray) -> None:
        if path.stat().st_size != table.nbytes:
            raise ValueError(f"{path.name} does not match the betting tree and card groups")
        with open(path, "rb", buffering=0) as file:
            left = memoryview(table).cast("B")
            while left:
                left = left[file.readinto(left[:1 << 28]):]

    def run(self, deals: int, workers: int = 1) -> int:
        """Train one more stage. Returns the number of deals, which is rounded up."""
        self.stage += 1
        pieces = math.ceil(deals / PIECE)
        stop = threading.Event()

        def work(number: int) -> None:
            for piece in range(number, pieces, workers):
                if stop.is_set():
                    return
                if _library.train_run(ctypes.byref(self.job), self.stage << 32 | piece, PIECE) < 0:
                    raise MemoryError("Not enough memory to train")

        with ThreadPoolExecutor(workers) as pool:
            try:
                list(pool.map(work, range(workers)))
            finally:
                stop.set()  # after an error or Ctrl-C, the other threads end soon
        return pieces * PIECE

    def save(self) -> None:
        """Write this stage."""
        self.save_as(self.stage)

    def save_as(self, stage: int) -> None:
        """The files get their names only when all of them are complete."""
        done = []
        for path, table in self._files(stage):
            part = path.with_name(path.name + ".part")
            table.tofile(part)
            done.append((part, path))
        for part, path in done:
            part.replace(path)


def main():
    parser = argparse.ArgumentParser(
        prog="pokerbot.train", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, help="a folder with slumbot2019's files")
    parser.add_argument("--deals", type=float, default=100, metavar="MILLIONS",
                        help="millions of deals in each stage (default: 100)")
    parser.add_argument("--stages", type=int, default=1,
                        help="how many stages to train, each saved in new files")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    if args.deals <= 0 or min(args.stages, args.workers) < 1:
        parser.error("--deals, --stages and --workers must be above zero")
    training = Training(args.folder)
    print(f"The tables take {training.size / 1e9:.1f} GB of memory, and so does each stage on "
          "disk.", flush=True)
    for _ in range(args.stages):
        begin = time.perf_counter()
        deals = training.run(round(args.deals * 1e6), args.workers)
        seconds = time.perf_counter() - begin
        training.save()
        print(f"Stage {training.stage}: {deals / 1e6:,.1f} million deals in {seconds:,.0f} s, "
              f"{deals / seconds / 1e6:.2f} million a second.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, MemoryError, RuntimeError, ValueError) as error:
        sys.exit(str(error))
    except KeyboardInterrupt:
        sys.exit("Stopped. The last saved stage is complete.")
