"""Play strategies trained for different stack sizes, each hand with the one that fits best.

Only the smaller of the two stacks can be won or lost, so that is the size that counts. Each
trained size is a game of its own (see `trained.py`). A hand between two sizes uses the nearest one:
its bets keep their share of the pot, and all in stays all in. With very few chips it goes all in or
folds before the flop, as solved exactly in `pushfold.py`.

The folder holds one `groups` folder with the card groups, which every size shares, and a folder
such as `20bb` per size. Chances are stored in steps of 1/255, a quarter of the trainer's file
size, and are only read from disk when needed.

`python -m pokerbot.depths FOLDER --add TRAINING` packs the folder of a training into FOLDER.
"""

import argparse
import math
import shutil
from functools import lru_cache
from pathlib import Path

import numpy as np

from pokerbot.game.cards import preflop_class
from pokerbot.game.table import BIG_BLIND, View
from pokerbot.strategies.baseline import file_sha256
from pokerbot.strategies.betting_tree import situations
from pokerbot.strategies.stacks import AnyStack, PushFoldSpot, Settings
from pokerbot.strategies.strategy import Decision, Strategy
from pokerbot.strategies.trained import (
    GROUPS, RIVER_GROUPS, TREE, CardGroup, Node, TrainedSpot, TrainedStrategy, open_groups,
    stack_in_play,
)

PUSH_FOLD = 4 * BIG_BLIND  # the largest stack that only goes all in or folds before the flop
SHARED = "groups"
CHANCES = "{street}-{player}.chances"
VISITS = "{street}-{player}-visits.npy"  # by the start of each situation's rows
STEPS = 255
BLOCK = 1 << 20  # rows packed at a time, to keep memory low


class TrainedSize(TrainedStrategy):
    """The strategy for one stack size, from a packed folder."""

    def __init__(self, folder: Path, groups):
        self._open(folder, groups, "u1", lambda street, player: CHANCES.format(
            street=street, player=player))
        visits = {key: folder / VISITS.format(street=key[0], player=key[1]) for key in self.widths}
        self._visits = {key: np.load(path) for key, path in visits.items()}
        self._files += visits.values()

    def _training(self, node: Node) -> int:
        return int(self._visits[node.street, node.player][node.start])


def has_sizes(folder: Path | str) -> bool:
    """Whether a folder holds packed stack sizes, and not a single training."""
    return any(Path(folder).glob("*bb"))


class DepthStrategy(Strategy):
    """Every trained size in a folder, used like a single strategy."""

    def __init__(self, folder: Path | str, push_fold: int = PUSH_FOLD):
        self.folder, self.push_fold = Path(folder), push_fold
        self._short = AnyStack(self, Settings(push_fold=push_fold))
        if not has_sizes(folder):
            raise FileNotFoundError(f"{folder} has no trained stack sizes")
        groups = open_groups(self.folder / SHARED)
        found = [TrainedSize(path, groups) for path in self.folder.glob("*bb")]
        self.sizes = {size.stack: size for size in sorted(found, key=lambda size: size.stack)}

    def nearest(self, view: View) -> TrainedSize:
        """The size trained for the stack in play, or the one closest to it as a ratio."""
        return self.sizes[nearest_stack(tuple(self.sizes), stack_in_play(view))]

    def spot(self, view: View) -> TrainedSpot | PushFoldSpot:
        if stack_in_play(view) <= self.push_fold:
            spot = self._short.push_fold_spot(view)
            if spot is not None:
                return spot
        return self.nearest(view).spot(view)

    def card_group(self, hole, board) -> tuple[str | None, CardGroup]:
        """The starting hand before the flop, and the group, which is the same for all sizes."""
        group = next(iter(self.sizes.values())).card_group(hole, board)
        return None if board else preflop_class(hole), group

    def decide_for(self, spot, group) -> Decision:
        """The action probabilities if the player to act held cards from `group`."""
        if isinstance(spot, PushFoldSpot):
            return self._short.decide_for(spot, group)
        return self.nearest(spot.view).decide_for(spot, group[1])

    def checksums(self) -> dict[str, str]:
        """SHA256 of every file this strategy was loaded from. Takes several seconds."""
        paths = [self.folder / SHARED / name for name in (*GROUPS, RIVER_GROUPS)]
        paths += [path for size in self.sizes.values() for path in size._files]
        return {str(path.relative_to(self.folder)): file_sha256(path) for path in sorted(paths)}


@lru_cache(maxsize=4096)
def nearest_stack(stacks: tuple[int, ...], stack: int) -> int:
    return min(stacks, key=lambda trained: abs(math.log(trained / stack)))


def pack(training: Path, folder: Path) -> Path:
    """Add the folder of a training, replacing the same size."""
    source = TrainedStrategy(training)
    _share_groups(training, folder / SHARED)
    target, partial = folder / f"{source.stack // BIG_BLIND}bb", folder / "partial"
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
            visits[key][node.start] = _pack_situation(source, node, files[key])
    finally:
        for file in files.values():
            file.close()
    for (street, player), counts in visits.items():
        np.save(partial / VISITS.format(street=street, player=player), counts)
    if target.exists():
        shutil.rmtree(target)
    return partial.rename(target)


def _share_groups(training: Path, shared: Path) -> None:
    """Copy the card groups, or make sure that they are the ones of the other sizes."""
    shared.mkdir(parents=True, exist_ok=True)
    for name in (*GROUPS, RIVER_GROUPS):
        if not (shared / name).exists():
            shutil.copyfile(training / name, shared / name)
        elif file_sha256(shared / name) != file_sha256(training / name):
            raise ValueError(f"{training / name} differs from the one the other sizes use")


def _pack_situation(source: TrainedStrategy, node: Node, file) -> int:
    """Write the chances of each action for each group of cards. Returns the sum of the training
    totals."""
    sums, hands = source._sums[node.street, node.player], source._hands[node.street]
    width, total = len(node.branches), 0
    table = sums[node.start * hands:(node.start + width) * hands].reshape(hands, width)
    for first in range(0, hands, BLOCK):
        rows = np.asarray(table[first:first + BLOCK])
        if rows.min() < 0:
            raise ValueError("A training total is too large for the trainer's file format")
        by_group = rows.sum(axis=1, dtype=np.int64, keepdims=True)
        np.rint(rows / np.maximum(by_group, 1) * STEPS).astype("u1").tofile(file)
        total += int(by_group.sum())
    return total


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
