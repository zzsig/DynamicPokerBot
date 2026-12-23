"""Play strategies trained for different stack sizes, each hand with the one that fits best.

Only the smaller of the two stacks can be won or lost, so that is the size that counts. Each
trained size is a game of its own, trained with slumbot2019 (see pokerbot/trained.py). A hand
between two sizes uses the nearest one: its bets keep their share of the pot, and all in stays
all in.

The folder holds one `groups` folder with the card groups, which every size shares, and a folder
such as `20bb` per size. Chances are stored in steps of 1/255, a quarter of the trainer's file
size, and are only read from disk when needed.

`python -m pokerbot.depths FOLDER --add TRAINING` packs a prepared training folder into FOLDER.
"""

import argparse
import math
import shutil
from functools import lru_cache
from pathlib import Path

import numpy as np

from pokerbot.baseline import file_sha256
from pokerbot.strategy import Decision
from pokerbot.table import BIG_BLIND, SMALL_BLIND, View
from pokerbot.trained import (
    GROUPS, RIVER_GROUPS, TREE, CardGroup, Node, TrainedSpot, TrainedStrategy, open_groups,
    read_tree, situations, stack_in_play, street_starts)

SHARED = "groups"
CHANCES = "{street}-{player}.chances"
VISITS = "{street}-{player}-visits.npy"  # by the start of each situation's rows
STEPS = 255
BLOCK = 1 << 20  # rows packed at a time, to keep memory low


class TrainedSize(TrainedStrategy):
    """The strategy for one stack size, from a packed folder."""

    def __init__(self, folder: Path, groups):
        self.folder = folder
        self.root, self.widths = read_tree((folder / TREE).read_bytes())
        self.stack = trained_stack(self.root)
        self._starts = street_starts(self.root)
        self._groups, self._river_groups, self._hands = groups
        self._files = [folder / TREE]
        self._sums, self._visits = {}, {}
        for (street, player), width in self.widths.items():
            path = folder / CHANCES.format(street=street, player=player)
            chances = np.memmap(path, dtype="u1", mode="r")
            if len(chances) != width * self._hands[street]:
                raise ValueError(f"{path} does not match the betting tree and card groups")
            visits = folder / VISITS.format(street=street, player=player)
            self._sums[street, player], self._visits[street, player] = chances, np.load(visits)
            self._files += [path, visits]

    def _training(self, node: Node) -> int:
        return int(self._visits[node.street, node.player][node.start])


class DepthStrategy:
    """Every trained size in a folder, used like a single strategy."""

    def __init__(self, folder: Path | str):
        self.folder = Path(folder)
        names = [path.name for path in self.folder.glob("*bb")]
        if not names:
            raise FileNotFoundError(f"{folder} has no trained stack sizes")
        groups = open_groups(self.folder / SHARED)
        found = [TrainedSize(self.folder / name, groups) for name in names]
        self.sizes = {size.stack: size for size in sorted(found, key=lambda size: size.stack)}

    def nearest(self, view: View) -> TrainedSize:
        """The size trained for the stack in play, or the one closest to it as a ratio."""
        return self.sizes[nearest_stack(tuple(self.sizes), stack_in_play(view))]

    def decide(self, view: View) -> Decision:
        return self.nearest(view).decide(view)

    def decide_all(self, view: View):
        return self.nearest(view).decide_all(view)

    def spot(self, view: View) -> TrainedSpot:
        return self.nearest(view).spot(view)

    def card_group(self, hole, board) -> CardGroup:
        return next(iter(self.sizes.values())).card_group(hole, board)  # the same for all sizes

    def decide_for(self, spot: TrainedSpot, group: CardGroup) -> Decision:
        return self.nearest(spot.view).decide_for(spot, group)

    def checksums(self) -> dict[str, str]:
        """SHA256 of every file this strategy was loaded from. Takes several seconds."""
        paths = [self.folder / SHARED / name for name in (*GROUPS, RIVER_GROUPS)]
        paths += [path for size in self.sizes.values() for path in size._files]
        return {str(path.relative_to(self.folder)): file_sha256(path) for path in sorted(paths)}


@lru_cache(maxsize=4096)
def nearest_stack(stacks: tuple[int, ...], stack: int) -> int:
    return min(stacks, key=lambda trained: abs(math.log(trained / stack)))


def trained_stack(root: Node) -> int:
    return SMALL_BLIND * max(node.level for node in root.raises)


def pack(training: Path, folder: Path) -> Path:
    """Add a training folder that `pokerbot.trained` has prepared, replacing the same size."""
    source = TrainedStrategy(training)
    shared = folder / SHARED
    shared.mkdir(parents=True, exist_ok=True)
    for name in (*GROUPS, RIVER_GROUPS):
        if not (shared / name).exists():
            shutil.copyfile(training / name, shared / name)
        elif file_sha256(shared / name) != file_sha256(training / name):
            raise ValueError(f"{training / name} differs from the one the other sizes use")
    stack = trained_stack(source.root)
    target, partial = folder / f"{stack // BIG_BLIND}bb", folder / "partial"
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir()
    shutil.copyfile(training / TREE, partial / TREE)
    visits = {key: np.zeros(width, dtype=np.int64) for key, width in source.widths.items()}
    files = {}
    try:
        for street, player in visits:
            files[street, player] = open(
                partial / CHANCES.format(street=street, player=player), "wb")
        for node in situations(source.root):
            key = node.street, node.player
            width, hands = len(node.branches), source._hands[node.street]
            start, total = node.start * hands, 0
            for first in range(0, hands, BLOCK):
                last = min(first + BLOCK, hands)
                rows = np.asarray(source._sums[key][start + first * width:start + last * width])
                rows = rows.reshape(-1, width)
                if rows.min() < 0:
                    raise ValueError("A training total is too large for the trainer's file format")
                total += int(rows.sum(dtype=np.int64))
                sums = np.maximum(rows.sum(axis=1, dtype=np.int64, keepdims=True), 1)
                np.rint(rows / sums * STEPS).astype("u1").tofile(files[key])
            visits[key][node.start] = total
    finally:
        for file in files.values():
            file.close()
    for (street, player), counts in visits.items():
        np.save(partial / VISITS.format(street=street, player=player), counts)
    if target.exists():
        shutil.rmtree(target)
    return partial.rename(target)


def main():
    parser = argparse.ArgumentParser(prog="pokerbot.depths", description=__doc__)
    parser.add_argument("folder", type=Path, help="where the packed sizes are")
    parser.add_argument("--add", type=Path, nargs="*", default=[], metavar="TRAINING",
                        help="training folders to pack into it")
    args = parser.parse_args()
    for training in args.add:
        print(f"Packed {pack(training, args.folder)}", flush=True)
    sizes = ", ".join(f"{stack / BIG_BLIND:g}" for stack in DepthStrategy(args.folder).sizes)
    print(f"{args.folder} can play stacks near {sizes} big blinds.")


if __name__ == "__main__":
    main()
