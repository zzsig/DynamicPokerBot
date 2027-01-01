"""Play a strategy that we trained ourselves, for one stack size.

`pokerbot/training/all_hands.py` trains it. The files have the format of slumbot2019
(https://github.com/ericgjackson/slumbot2019, MIT licence), a C++ trainer that prepares the betting
tree and the card groups. Nothing from it is copied into this repository.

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
"""

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from pokerbot.game.boards import margins
from pokerbot.game.cards import CARD, strength
from pokerbot.game.suits import find_board, hand_number, rename
from pokerbot.game.table import BIG_BLIND, FOLD, SMALL_BLIND, STREETS, Action, PlayerActed, View
from pokerbot.strategies.baseline import file_sha256
from pokerbot.strategies.betting_tree import (
    Node, distance, read_raise, read_tree, street_starts, trained_stack,
)
from pokerbot.strategies.strategy import Decision, Strategy, rule_action

# The trainer's files.
TREE = "betting_tree.holdem.2.small"
GROUPS = ("buckets.holdem.13.4.3.null.0", "buckets.holdem.13.4.3.null.1",
          "buckets.holdem.13.4.3.hs.2")
RIVER_GROUPS = "river-groups.npy"  # the group for each margin plus MAX_MARGIN, or -1
SUMS = "sumprobs.x.0.0.{street}.{stage}.p{player}.i"
# Wins minus losses against the 990 hands an opponent can hold on the river.
MAX_MARGIN = 990
# How many times larger or smaller than the real one a trained pot may be when a street begins.
MAX_DRIFT = 1.5


def stack_in_play(view: View) -> int:
    """The chips the player with fewer of them started the hand with. More can never be lost."""
    return min(map(sum, zip(view.stacks, view.contributed)))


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


class TrainedStrategy(Strategy):
    def __init__(self, folder: Path | str):
        folder = Path(folder)
        stage = latest_stage(folder)
        self._open(folder, open_groups(folder), "<i4", lambda street, player: SUMS.format(
            street=STREETS.index(street), stage=stage, player=player))
        self._files += [folder / name for name in (*GROUPS, RIVER_GROUPS)]

    def _open(self, folder: Path, groups, dtype: str, name) -> None:
        """Open the betting tree and the numbers in the file `name(street, player)` of each."""
        self.folder = folder
        self.root, self.widths = read_tree((folder / TREE).read_bytes())
        self.stack = trained_stack(self.root)
        self._starts = street_starts(self.root)
        self._groups, self._river_groups, self._hands = groups
        self._files, self._sums = [folder / TREE], {}
        for (street, player), width in self.widths.items():
            path = folder / name(street, player)
            self._sums[street, player] = np.memmap(path, dtype=dtype, mode="r")
            if len(self._sums[street, player]) != width * self._hands[street]:
                raise ValueError(f"{path} does not match the betting tree and card groups")
            self._files.append(path)

    def checksums(self) -> dict[str, str]:
        """SHA256 of every file this strategy was loaded from. Takes several seconds."""
        return {path.name: file_sha256(path) for path in sorted(self._files)}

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
        number, suits = find_board(board)
        renamed = [rename(CARD[card], suits) for card in board]
        hand = hand_number([rename(card, suits) for card in cards], renamed)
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
        contributed[view.button] = SMALL_BLIND
        contributed[1 - view.button] = BIG_BLIND
        readings = [Reading(self.root)]
        starts, start_level = readings, BIG_BLIND  # of this street
        sources = {"exact"}
        for event in view.history:
            level = max(contributed)
            if not isinstance(event, PlayerActed):
                kept = self._close_enough(readings, level)
                if not kept:
                    kept = [Reading(self._similar_start(event.street, level))]
                    sources.add("jumped")
                readings = starts = kept
                start_level = level
            elif event.action.kind != "raise":
                contributed[event.seat] += event.paid
                readings = [_passive(reading) for reading in readings]
                continue
            else:
                contributed[event.seat] += event.paid
                able = [reading for reading in readings if reading.node.raises]
                if not able:  # read it as the first raise of the street
                    is_button = event.seat == view.button
                    able = [reading if reading.node.player == is_button else _passive(reading)
                            for reading in starts]
                    level = start_level
                    sources.add("shortened")
                readings = [Reading(node, reading.share * share, never_folds) for reading in able
                            for node, share, never_folds in read_raise(
                                reading.node, level, contributed[event.seat], stack)]
            if any(r.node.level * SMALL_BLIND != max(contributed) for r in readings):
                sources.add("translated")
        whole = sum(reading.share for reading in readings)
        return ([Reading(r.node, r.share / whole, r.never_folds) for r in readings],
                max(sources, key=SOURCES.index))

    @staticmethod
    def _close_enough(readings: list[Reading], level: int) -> list[Reading]:
        """At the start of a street: leave out the readings where the trained players are already
        all in, or have put in far more or less than the real ones."""
        return [reading for reading in readings if len(reading.node.branches) > 1
                and distance(reading.node, level) <= math.log(MAX_DRIFT)]

    def _similar_start(self, street: str, level: int) -> Node:
        """The best trained start of a street with about this much put in by each player."""
        closest = min(distance(node, level) for node in self._starts[street])
        return max((node for node in self._starts[street] if distance(node, level) == closest),
                   key=self._training)

    @lru_cache(maxsize=None)
    def _training(self, node: Node) -> int:
        first = node.start * self._hands[node.street]
        size = len(node.branches) * self._hands[node.street]
        return int(self._sums[node.street, node.player][first:first + size].sum(dtype=np.int64))


def _passive(reading: Reading) -> Reading:
    """What a check or call leads to."""
    return Reading(reading.node.branches[0], reading.share)


def latest_stage(folder: Path) -> int:
    """The number of the last training stage that was saved."""
    stages = [int(path.name.split(".")[5]) for path in folder.glob(
        SUMS.format(street=0, stage="*", player=0))]
    if not stages:
        raise FileNotFoundError(f"{folder} has no trained strategy")
    return max(stages)
