"""Play a strategy that we trained ourselves with slumbot2019.

slumbot2019 (https://github.com/ericgjackson/slumbot2019, MIT licence) is a C++ trainer. This
module reads the files it writes, so nothing from it is copied into this repository. The bot
does not use this strategy unless asked to.

The trained game is smaller than the real one in two ways:

- Cards. Before the flop and on the flop every different hand has its own row. On the turn and
  river, hands share a row when they are equally strong against a random hand. For the turn that
  means the middle result over all river cards.
- Bets. Only a few raise sizes exist, and only a few raises per street. A size in between is read
  as a mix of the two nearest trained sizes, with shares from the pseudo-harmonic mapping
  (Ganzfried and Sandholm, 2013,
  https://www.cs.cmu.edu/~sandholm/reverse%20mapping.ijcai13.pdf). They pick one size at random
  and stay with it for the hand. Here every decision averages over both, so the probabilities
  that `decide_for` returns are exactly the ones played.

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
from pokerbot.opponents import strength
from pokerbot.strategy import Decision, rule_action
from pokerbot.table import (
    BIG_BLIND, FOLD, SMALL_BLIND, STREETS, Action, PlayerActed, View,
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
# How many times larger or smaller than the real one a trained pot may be when a street begins.
MAX_DRIFT = 1.5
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
def margins(board: tuple[str, ...]) -> dict[tuple[int, int], int]:
    """For each hand (higher card number first), hands it beats minus hands that beat it.

    Before the river, this compares the hands as they are now.
    """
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
    result = np.searchsorted(ranked, mine) + np.searchsorted(ranked, mine, "right") - len(mine)
    # An opponent cannot hold either of our cards, so take those hands out again.
    against = np.sign(values[:, :, None] - values[:, None, :])
    against[:, np.arange(count), np.arange(count)] = 0
    against[np.arange(count)[:, None], np.arange(count)[None, :], np.arange(count)[:, None]] = 0
    with_card = against.sum(axis=2)
    result = result - with_card[rows, columns] - with_card[columns, rows]
    return {(cards[j], cards[i]): int(margin) for i, j, margin in zip(rows, columns, result)}


# Betting.

@dataclass(eq=False)
class Node:
    """A betting situation. `level` is how much each player must have put in to continue."""

    street: str
    player: int  # 1 for the button
    level: int  # in small blinds
    is_call: bool  # whether the first branch is a check or call
    is_fold: bool  # whether there is a branch for folding
    branches: list["Node"] = field(default_factory=list, repr=False)
    is_all_in: bool = False
    start: int = 0  # where this node's rows start in the file, counted in actions per hand

    @property
    def raises(self) -> list["Node"]:
        return self.branches[self.is_call + self.is_fold:]


_RECORD = Struct("<IHHHBB")


def read_tree(data: bytes) -> tuple[Node, dict]:
    """The first situation, and how many actions each (street, player) file has per hand."""
    widths, numbers, nodes, position = {}, {}, [], 0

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
        nodes.append(node)
        if count > 1:  # the trainer stores nothing where there is no choice
            node.start = widths.get((street, player), 0)
            widths[street, player] = node.start + count
        node.branches = [read() for _ in range(count)]
        return node

    root = read()
    if position != len(data):
        raise ValueError("The betting tree has unread data")
    stack = max(node.level for node in nodes)  # every tree here has all-in raises
    for node in nodes:
        node.is_all_in = node.level == stack
    return root, widths


def situations(root: Node):
    """Every situation with a choice, in the order of the trainer's files."""
    if len(root.branches) > 1:
        yield root
    for branch in root.branches:
        yield from situations(branch)


def street_starts(root: Node) -> dict[str, list[Node]]:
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


def stack_in_play(view: View) -> int:
    """The chips the player with fewer of them started the hand with. More can never be lost."""
    return min(map(sum, zip(view.stacks, view.contributed)))


def _distance(node: Node, level: int) -> float:
    """How far the trained amount put in by each player is from the real one, as a log ratio."""
    return abs(math.log(node.level * SMALL_BLIND / level))


def read_raise(node: Node, level: int, raised_to: int,
               stack: int) -> list[tuple[Node, float, bool]]:
    """The trained raises that stand for a raise from `level` to `raised_to` chips.

    `stack` is what being all in takes. It need not be the trained stack: all in always stands
    for all in. Each comes with its share, and with whether to call where the trained row folds. That is for
    raises below the smallest trained one: the smaller they are, the less they can make us fold.
    """
    targets = [stack if branch.is_all_in
               else min(stack, round(level * branch.level / node.level)) for branch in node.raises]
    if raised_to >= targets[-1]:
        return [(node.raises[-1], 1.0, False)]
    if raised_to in targets:
        return [(node.raises[targets.index(raised_to)], 1.0, False)]
    above = next(i for i, target in enumerate(targets) if target > raised_to)
    size, high = ((amount - level) / (2 * level) for amount in (raised_to, targets[above]))
    low = (targets[above - 1] - level) / (2 * level) if above else 0.0
    share_of_low = (high - size) * (1 + low) / ((high - low) * (1 + size))
    return [(node.raises[max(above - 1, 0)], share_of_low, above == 0),
            (node.raises[above], 1 - share_of_low, False)]


# How a decision was found, from the closest match to the most distant one.
SOURCES = (
    "exact",  # this betting was trained
    "translated",  # some size was read as similar ones
    "jumped",  # a street began with no trained pot close enough, so the closest one stands in
    "shortened",  # more raises than were trained, read as one bet of the same total size
)


@dataclass(frozen=True, slots=True)
class Reading:
    """One trained situation that stands for the real one, with its share of the decision."""

    node: Node
    share: float = 1.0
    never_folds: bool = False


@dataclass(frozen=True, slots=True)
class CardGroup:
    """The row that some cards share, and how they do now against a random hand (0 to 1)."""

    number: int
    strength: float


@dataclass(frozen=True, slots=True)
class TrainedSpot:
    """A decision, matched to trained betting situations."""

    view: View
    actions: tuple[Action, ...]
    readings: tuple[Reading, ...]
    columns: tuple[tuple[int, ...], ...]  # for each reading's actions, their places in `actions`
    source: str


def open_groups(folder: Path) -> tuple[list, np.ndarray, dict[str, int]]:
    """The card groups before the river, those on the river, and how many each street has."""
    groups = [np.memmap(folder / name, mode="r", dtype=dtype)
              for name, dtype in zip(GROUPS, ("<u2", "<i4", "<u2"))]
    river = np.load(folder / RIVER_GROUPS)
    return groups, river, dict(zip(STREETS, (int(part.max()) + 1 for part in (*groups, river))))


class TrainedStrategy:
    def __init__(self, folder: Path | str):
        self.folder = Path(folder)
        if not (self.folder / RIVER_GROUPS).exists():
            raise FileNotFoundError(f"Run `python -m pokerbot.trained {folder}` first")
        self.root, self.widths = read_tree((self.folder / TREE).read_bytes())
        self._starts = street_starts(self.root)
        self._groups, self._river_groups, self._hands = open_groups(self.folder)
        self._files = [self.folder / name for name in (TREE, *GROUPS, RIVER_GROUPS)]
        self._sums = {}
        stage = latest_stage(self.folder)
        for (street, player), width in self.widths.items():
            number = STREETS.index(street)
            path = self.folder / SUMS.format(street=number, stage=stage, player=player)
            sums = np.memmap(path, dtype="<i4", mode="r")
            if len(sums) != width * self._hands[street]:
                raise ValueError(f"{path.name} does not match the betting tree and card groups")
            self._sums[street, player] = sums
            self._files.append(path)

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

    def card_group(self, hole, board) -> CardGroup:
        """What the strategy knows about the cards."""
        cards = CARD[hole[0]], CARD[hole[1]]
        board = tuple(board)
        if not board:
            return CardGroup(int(self._groups[0][hand_number(cards)]), strength(tuple(hole), ()))
        # The order of the board does not matter here, so sorting saves work.
        margin = margins(tuple(sorted(board)))[max(cards), min(cards)]
        free = 50 - len(board)
        ahead = (margin / (free * (free - 1) // 2) + 1) / 2
        if len(board) == 5:
            number = int(self._river_groups[margin + MAX_MARGIN])
            if number < 0:
                raise ValueError(f"{RIVER_GROUPS} has no group for a margin of {margin}")
            return CardGroup(number, ahead)
        number, suits = _find_board(board)
        renamed = [_rename(CARD[card], suits) for card in board]
        hand = hand_number([_rename(card, suits) for card in cards], renamed)
        free = 52 - len(board)
        return CardGroup(
            int(self._groups[len(board) - 2][number * (free * (free - 1) // 2) + hand]), ahead)

    def spot(self, view: View) -> TrainedSpot:
        readings, source = self._read(view)
        played = [self._real_actions(view, reading.node) for reading in readings]
        actions = tuple(dict.fromkeys(action for row in played for action in row))
        columns = tuple(tuple(map(actions.index, row)) for row in played)
        return TrainedSpot(view, actions, tuple(readings), columns, source)

    def _real_actions(self, view: View, node: Node) -> list[Action]:
        """What each trained action at `node` means in this hand."""
        level = max(view.contributed)
        earlier = view.contributed[view.seat] - view.street_bets[view.seat]
        actions = [view.passive] * node.is_call + [FOLD] * node.is_fold
        for branch in node.raises:
            if not view.can_raise:
                actions.append(view.passive)
            elif branch.is_all_in:
                actions.append(view.raise_to(view.max_raise_to))
            else:
                actions.append(view.raise_to(round(level * branch.level / node.level) - earlier))
        return actions

    def decide_for(self, spot: TrainedSpot, group: CardGroup) -> Decision:
        """The action probabilities if the player to act held cards from `group`."""
        probabilities = [0.0] * len(spot.actions)
        passive = spot.actions.index(spot.view.passive)
        trained = 0.0
        for reading, columns in zip(spot.readings, spot.columns):
            row = self._row(reading.node, group.number)
            total = sum(row)
            if not total:
                continue
            trained += reading.share
            for column, weight in zip(columns, row):
                if reading.never_folds and spot.actions[column] == FOLD:
                    column = passive
                probabilities[column] += reading.share * weight / total
        if not trained:  # training never got here with these cards
            action = rule_action(spot.view, spot.actions, group.strength)
            return Decision(spot.actions, tuple(float(a == action) for a in spot.actions), "rule")
        return Decision(spot.actions, tuple(p / trained for p in probabilities), spot.source)

    def _row(self, node: Node, group: int) -> list[int]:
        width = len(node.branches)
        start = node.start * self._hands[node.street] + group * width
        row = self._sums[node.street, node.player][start:start + width].tolist()
        if min(row) < 0:
            raise ValueError("A training total is too large for the trainer's file format")
        return row

    def _read(self, view: View) -> tuple[list[Reading], str]:
        """The trained situations that stand for this one, and how they were found."""
        stack = stack_in_play(view)
        contributed = [0, 0]
        contributed[view.button] = min(SMALL_BLIND, stack)
        contributed[1 - view.button] = min(BIG_BLIND, stack)
        readings = starts = [Reading(self.root)]
        start_level = max(contributed)
        source = 0
        for event in view.history:
            level = max(contributed)
            if not isinstance(event, PlayerActed):
                # Drop the readings where the trained players are already all in, or have put in
                # far more or less than the real ones.
                readings = [r for r in readings if len(r.node.branches) > 1
                            and _distance(r.node, level) <= math.log(MAX_DRIFT)]
                if not readings:
                    readings = [Reading(self._similar_start(event.street, level))]
                    source = max(source, SOURCES.index("jumped"))
                starts, start_level = readings, level
            else:
                contributed[event.seat] += event.paid
                if event.action.kind != "raise":
                    readings = [Reading(r.node.branches[0], r.share) for r in readings]
                    continue
                able = [reading for reading in readings if reading.node.raises]
                if not able:
                    source = max(source, SOURCES.index("shortened"))
                    level = start_level
                    is_button = event.seat == view.button
                    able = [r if r.node.player == is_button
                            else Reading(r.node.branches[0], r.share) for r in starts]
                readings = [Reading(node, reading.share * share, never_folds) for reading in able
                            for node, share, never_folds in read_raise(
                                reading.node, level, contributed[event.seat], stack)]
            if any(r.node.level * SMALL_BLIND != max(contributed) for r in readings):
                source = max(source, SOURCES.index("translated"))
        whole = sum(reading.share for reading in readings)
        return [Reading(r.node, r.share / whole, r.never_folds) for r in readings], SOURCES[source]

    def _similar_start(self, street: str, level: int) -> Node:
        """The best trained start of a street with about this much put in by each player."""
        closest = min(_distance(node, level) for node in self._starts[street])
        return max((node for node in self._starts[street] if _distance(node, level) == closest),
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
        found = margins(tuple(sorted(DECK[card] for card in board)))
        margin = next(m for hole, m in found.items() if hand_number(hole, board) == hand)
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
