"""Play a strategy that we trained ourselves with slumbot2019.

slumbot2019 (https://github.com/ericgjackson/slumbot2019, MIT licence) is a C++ trainer. This
module reads the files it writes, so nothing from it is copied into this repository. The bot
does not use this strategy unless asked to.

The trained game is smaller than the real one in two ways:

- Cards. Before the flop and on the flop every different hand has its own row. On the turn and
  river, hands share a row when they are equally strong against a random hand. For the turn that
  means the middle result over all river cards.
- Bets. Only a few raise sizes exist, and only a few raises per street. Another size is read as
  one of the two nearest trained sizes, chosen with the pseudo-harmonic mapping (Ganzfried and
  Sandholm, 2013, https://www.cs.cmu.edu/~sandholm/reverse%20mapping.ijcai13.pdf).

`python -m pokerbot.trained FOLDER` prepares a training folder. It needs the trainer's large
file of river groups once, and writes the small table that replaces it.
"""

import argparse
import math
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import combinations, islice, permutations
from pathlib import Path
from struct import Struct

import eval7
import numpy as np

from pokerbot.baseline import file_sha256
from pokerbot.cards import COMBOS, DECK, EVAL7
from pokerbot.strategy import Decision
from pokerbot.table import (
    BIG_BLIND, FOLD, SMALL_BLIND, STACK, STREETS, Action, PlayerActed, View,
)

# The trainer counts in small blinds, and numbers cards the way `DECK` is ordered.
CARD = {name: number for number, name in enumerate(DECK)}
TREE = "betting_tree.holdem.2.small"
GROUPS = ("buckets.holdem.13.4.3.null.0", "buckets.holdem.13.4.3.null.1",
          "buckets.holdem.13.4.3.hs.2")
RIVER_GROUPS_RAW = "buckets.holdem.13.4.3.hs.3"  # 5.5 GB, only needed to prepare a folder
RIVER_GROUPS = "river-groups.npy"
SUMS = "sumprobs.x.0.0.{street}.{stage}.p{player}.i"
# Wins minus losses against the 990 hands an opponent can hold on the river.
MAX_MARGIN = 990
SUIT_ORDERS = tuple(permutations(range(4)))


# Cards. The trainer keeps one board for each set of boards that differ only by suit names.

def _rename(card: int, suits) -> int:
    return card // 4 * 4 + suits[card % 4]


@lru_cache(maxsize=1)
def _flops() -> tuple:
    """Each different flop, highest card first, with the suit changes that leave it the same."""
    result = []
    for low, middle, high in combinations(range(52), 3):
        flop = (high, middle, low)
        versions = [tuple(sorted((_rename(card, suits) for card in flop), reverse=True))
                    for suits in SUIT_ORDERS]
        if flop == min(versions):
            same = [suits for suits, version in zip(SUIT_ORDERS, versions) if version == flop]
            result.append((flop, same))
    return tuple(sorted(result))


def _add_card(boards):
    for board, same in boards:
        for card in range(52):
            if card not in board and card == min(_rename(card, suits) for suits in same):
                yield board + (card,), [s for s in same if _rename(card, s) == card]


def different_boards(street: str):
    """Every different board of a street, in the trainer's order."""
    boards = _flops()
    for _ in range(STREETS.index(street) - 1):
        boards = _add_card(boards)
    return (board for board, _ in boards)


@lru_cache(maxsize=3)
def _board_numbers(street: str) -> dict:
    return {board: number for number, board in enumerate(different_boards(street))}


@lru_cache(maxsize=1024)
def _find_board(board: tuple[str, ...]) -> tuple[int, tuple]:
    """The trainer's number for a board, and the suit change that turns ours into theirs."""
    numbers = _board_numbers(STREETS[len(board) - 2])
    cards = [CARD[card] for card in board]
    for suits in SUIT_ORDERS:
        renamed = [_rename(card, suits) for card in cards]
        found = numbers.get((*sorted(renamed[:3], reverse=True), *renamed[3:]))
        if found is not None:
            return found, suits
    raise ValueError(f"{board} is not a board")


def hand_number(hole, board=()) -> int:
    """Position of a hand (card numbers) among all hands that avoid the board."""
    high, low = max(hole), min(hole)
    high -= sum(card < high for card in board)
    low -= sum(card < low for card in board)
    return high * (high - 1) // 2 + low


@lru_cache(maxsize=256)
def river_margins(board: tuple[str, ...]) -> dict[tuple[int, int], int]:
    """For each hand (higher card number first), hands it beats minus hands that beat it."""
    shared = [EVAL7[card] for card in board]
    cards = [CARD[card] for card in DECK if card not in board]
    count = len(cards)
    values = np.zeros((count, count), dtype=np.int64)
    for i, j in combinations(range(count), 2):
        values[i, j] = values[j, i] = eval7.evaluate(
            [EVAL7[DECK[cards[i]]], EVAL7[DECK[cards[j]]], *shared])
    rows, columns = np.triu_indices(count, 1)
    mine = values[rows, columns]
    ranked = np.sort(mine)
    margins = np.searchsorted(ranked, mine) + np.searchsorted(ranked, mine, "right") - len(mine)
    # An opponent cannot hold either of our cards, so take those hands out again.
    against = np.sign(values[:, :, None] - values[:, None, :])
    against[:, np.arange(count), np.arange(count)] = 0
    against[np.arange(count)[:, None], np.arange(count)[None, :], np.arange(count)[:, None]] = 0
    with_card = against.sum(axis=2)
    margins = margins - with_card[rows, columns] - with_card[columns, rows]
    return {(cards[j], cards[i]): int(margin) for i, j, margin in zip(rows, columns, margins)}


# Betting.

@dataclass(eq=False)
class Node:
    """A betting situation. `level` is how much each player must have put in to continue."""

    street: str
    player: int  # 1 for the button
    level: int  # in small blinds
    is_call: bool  # whether the first branch is a check or call
    is_fold: bool  # whether there is a branch for folding
    branches: list["Node"] = field(default_factory=list)
    start: int = 0  # where this node's rows start in the file, counted in actions per hand

    @property
    def raises(self) -> list["Node"]:
        return self.branches[self.is_call + self.is_fold:]


_RECORD = Struct("<IHHHBB")


def read_tree(data: bytes) -> tuple[Node, dict]:
    """The first situation, and how many actions each (street, player) file has per hand."""
    widths, numbers, position = {}, {}, 0

    def read() -> Node:
        nonlocal position
        number, level, count, flags, player, _ = _RECORD.unpack_from(data, position)
        position += _RECORD.size
        street = STREETS[flags >> 3 & 3]
        if count:
            # The trainer can also share situations between betting histories. That format
            # repeats a number and leaves out the branches.
            if number != numbers.setdefault((street, player), 0):
                raise ValueError("Betting trees that share situations are not supported")
            numbers[street, player] += 1
        node = Node(street, player, level, bool(flags & 1), bool(flags & 2))
        if count > 1:  # the trainer stores nothing where there is no choice
            node.start = widths.get((street, player), 0)
            widths[street, player] = node.start + count
        node.branches = [read() for _ in range(count)]
        return node

    root = read()
    if position != len(data):
        raise ValueError("The betting tree has unread data")
    return root, widths


def _street_starts(root: Node) -> dict[str, list[Node]]:
    """The situations that begin each later street, leaving out those where all is in."""
    starts = {street: [] for street in STREETS[1:]}
    waiting = [root]
    while waiting:
        node = waiting.pop()
        for branch in node.branches:
            if len(branch.branches) > 1:
                waiting.append(branch)
                if branch.street != node.street:
                    starts[branch.street].append(branch)
    return starts


def read_raise(node: Node, level: int, raised_to: int) -> Node:
    """The trained raise that stands for a raise from `level` to `raised_to` chips."""
    sizes = [((STACK if branch.level * SMALL_BLIND == STACK else level * branch.level / node.level)
              - level) / (2 * level) for branch in node.raises]
    size = (raised_to - level) / (2 * level)
    if size >= sizes[-1]:
        return node.raises[-1]
    if size <= sizes[0]:
        return node.raises[0]
    above = next(i for i, trained in enumerate(sizes) if trained > size)
    low, high = sizes[above - 1], sizes[above]
    share_of_low = (high - size) * (1 + low) / ((high - low) * (1 + size))
    return node.raises[above - 1 if share_of_low >= 0.5 else above]


@dataclass(frozen=True, slots=True)
class TrainedSpot:
    """A decision, matched to a trained betting situation."""

    view: View
    actions: tuple[Action, ...]
    node: Node
    columns: tuple[int, ...]  # for each trained action, its place in `actions`
    # "exact": this betting was trained. "translated": some size was read as a similar one, or
    # the hand went on after a bet that was read as all in.
    # "shortened": more raises than were trained, read as one bet of the same total size.
    source: str


class TrainedStrategy:
    def __init__(self, folder: Path | str):
        self.folder = Path(folder)
        if not (self.folder / RIVER_GROUPS).exists():
            raise FileNotFoundError(f"Run `python -m pokerbot.trained {folder}` first")
        self.root, widths = read_tree((self.folder / TREE).read_bytes())
        self._starts = _street_starts(self.root)
        self._groups = [np.memmap(self.folder / name, mode="r", dtype=dtype)
                        for name, dtype in zip(GROUPS, ("<u2", "<i4", "<u2"))]
        self._river_groups = np.load(self.folder / RIVER_GROUPS)
        hands = [int(groups.max()) + 1 for groups in (*self._groups, self._river_groups)]
        self._files = [self.folder / name for name in (TREE, *GROUPS, RIVER_GROUPS)]
        self._sums = {}
        stage = latest_stage(self.folder)
        for (street, player), width in widths.items():
            number = STREETS.index(street)
            path = self.folder / SUMS.format(street=number, stage=stage, player=player)
            sums = np.memmap(path, dtype="<i4", mode="r")
            if len(sums) != width * hands[number]:
                raise ValueError(f"{path.name} does not match the betting tree and card groups")
            self._sums[street, player] = sums
            self._files.append(path)
        self._hands = dict(zip(STREETS, hands))

    def checksums(self) -> dict[str, str]:
        """SHA256 of every file this strategy was loaded from. Takes several seconds."""
        return {path.name: file_sha256(path) for path in sorted(self._files)}

    def decide(self, view: View) -> Decision:
        """The strategy's action probabilities for the player to act."""
        return self.decide_for(self.spot(view), self.card_group(view.hole, view.board))

    def decide_all(self, view: View) -> tuple[tuple[Action, ...], np.ndarray]:
        """The strategy for every hand the player to act could hold, ignoring `view.hole`.

        Returns the actions and one row of probabilities per hand, in the order of
        `pokerbot.cards.COMBOS`. Hands that use a board card get a row of zeros.
        """
        spot = self.spot(view)
        table = np.zeros((len(COMBOS), len(spot.actions)))
        for i, hole in enumerate(COMBOS):
            if hole[0] not in view.board and hole[1] not in view.board:
                table[i] = self.decide_for(spot, self.card_group(hole, view.board)).probabilities
        return spot.actions, table

    def card_group(self, hole, board) -> int:
        """The number of the row that these cards share with similar hands."""
        cards = CARD[hole[0]], CARD[hole[1]]
        board = tuple(board)
        if not board:
            return int(self._groups[0][hand_number(cards)])
        if len(board) == 5:
            # The order of the board does not matter here, so sorting saves work.
            margin = river_margins(tuple(sorted(board)))[max(cards), min(cards)]
            return int(self._river_groups[margin + MAX_MARGIN])
        number, suits = _find_board(board)
        renamed = [_rename(CARD[card], suits) for card in board]
        hand = hand_number([_rename(card, suits) for card in cards], renamed)
        free = 52 - len(board)
        return int(self._groups[len(board) - 2][number * (free * (free - 1) // 2) + hand])

    def spot(self, view: View) -> TrainedSpot:
        node, source = self._find(view)
        level = max(view.contributed)
        earlier = view.contributed[view.seat] - view.street_bets[view.seat]
        played = [view.passive] * node.is_call + [FOLD] * node.is_fold
        for branch in node.raises:
            if not view.can_raise:
                played.append(view.passive)
            elif branch.level * SMALL_BLIND == STACK:
                played.append(view.raise_to(view.max_raise_to))
            else:
                played.append(view.raise_to(round(level * branch.level / node.level) - earlier))
        actions = tuple(dict.fromkeys(played))
        return TrainedSpot(view, actions, node, tuple(map(actions.index, played)), source)

    def decide_for(self, spot: TrainedSpot, group: int) -> Decision:
        """The action probabilities if the player to act held cards from `group`."""
        node = spot.node
        width = len(node.branches)
        start = node.start * self._hands[node.street] + group * width
        row = self._sums[node.street, node.player][start:start + width].tolist()
        total = sum(row)
        probabilities = [0.0] * len(spot.actions)
        if not total:
            # Training never got here. Like the trainer, check or call.
            probabilities[spot.actions.index(spot.view.passive)] = 1.0
            return Decision(spot.actions, tuple(probabilities), "untrained")
        for column, weight in zip(spot.columns, row):
            probabilities[column] += weight / total
        return Decision(spot.actions, tuple(probabilities), spot.source)

    def _find(self, view: View) -> tuple[Node, str]:
        """The trained betting situation closest to this one, and how it was found."""
        contributed = [0, 0]
        contributed[view.button], contributed[1 - view.button] = SMALL_BLIND, BIG_BLIND
        node = start = self.root
        source = "exact"
        for event in view.history:
            if not isinstance(event, PlayerActed):
                if len(node.branches) < 2:  # all in, in the trained game only
                    node = self._similar_start(event.street, contributed[0])
                start = node
            else:
                level = max(contributed)
                contributed[event.seat] += event.paid
                if event.action.kind != "raise":
                    node = node.branches[0]
                    continue
                raised_to = contributed[event.seat]
                if node.raises:
                    node = read_raise(node, level, raised_to)
                else:
                    source = "shortened"
                    node = start
                    if node.player != (event.seat == view.button):
                        node = node.branches[0]
                    node = read_raise(node, node.level * SMALL_BLIND, raised_to)
            if source == "exact" and node.level * SMALL_BLIND != max(contributed):
                source = "translated"
        return node, source

    def _similar_start(self, street: str, level: int) -> Node:
        """The best trained start of a street with about this much put in by each player."""
        def distance(node):
            return abs(math.log(node.level * SMALL_BLIND / level))

        closest = min(map(distance, self._starts[street]))
        return max((node for node in self._starts[street] if distance(node) == closest),
                   key=self._training)

    @lru_cache(maxsize=None)
    def _training(self, node: Node) -> int:
        first = node.start * self._hands[node.street]
        size = len(node.branches) * self._hands[node.street]
        return int(self._sums[node.street, node.player][first:first + size].sum(dtype=np.int64))


def latest_stage(folder: Path) -> int:
    """The number of the last training stage that was saved."""
    stages = [int(path.name.split(".")[5]) for path in folder.glob(
        SUMS.format(street=0, stage="*", player=0))]
    if not stages:
        raise FileNotFoundError(f"{folder} has no trained strategy")
    return max(stages)


def prepare(folder: Path) -> None:
    """Work out which river group each margin has, from the trainer's own file."""
    raw = np.memmap(folder / RIVER_GROUPS_RAW, dtype="<u2", mode="r")
    hands_per_board = 47 * 46 // 2
    # Groups are numbered in the order they first appear, so each new one raises the maximum.
    firsts, known = [], 0
    block = hands_per_board * 20_000
    for offset in range(0, len(raw), block):
        part = np.asarray(raw[offset:offset + block])
        while part.max() >= known:
            firsts.append(offset + int(np.argmax(part >= known)))
            known += 1
    table = np.full(2 * MAX_MARGIN + 1, -1, dtype=np.int32)
    boards = {first // hands_per_board for first in firsts}
    in_order = enumerate(islice(different_boards("river"), max(boards) + 1))
    wanted = {number: board for number, board in in_order if number in boards}
    for group, first in enumerate(firsts):
        number, hand = divmod(first, hands_per_board)
        board = wanted[number]
        margins = river_margins(tuple(sorted(DECK[card] for card in board)))
        margin = next(m for hole, m in margins.items() if hand_number(hole, board) == hand)
        if table[margin + MAX_MARGIN] != -1:
            raise ValueError("Two river groups have the same strength")
        table[margin + MAX_MARGIN] = group
    np.save(folder / RIVER_GROUPS, table)


def main():
    parser = argparse.ArgumentParser(prog="pokerbot.trained", description=__doc__)
    parser.add_argument("folder", type=Path, help="a folder with slumbot2019's files")
    folder = parser.parse_args().folder
    prepare(folder)
    TrainedStrategy(folder)
    print(f"The strategy in {folder} is ready.")


if __name__ == "__main__":
    main()
