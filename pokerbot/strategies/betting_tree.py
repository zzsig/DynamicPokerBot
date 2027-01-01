"""The betting that a strategy was trained for, as a tree of situations.

The trainer counts chips in small blinds.
"""

import math
from dataclasses import dataclass, field
from struct import Struct

from pokerbot.game.table import SMALL_BLIND, STREETS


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


def distance(node: Node, level: int) -> float:
    """How far the trained amount put in by each player is from the real one, as a log ratio."""
    return abs(math.log(node.level * SMALL_BLIND / level))


def trained_stack(root: Node) -> int:
    """The chips each player had in training."""
    return SMALL_BLIND * max(node.level for node in root.raises)


def read_raise(node: Node, level: int, raised_to: int,
               stack: int) -> list[tuple[Node, float, bool]]:
    """The trained raises that stand for a raise from `level` to `raised_to` chips.

    `stack` is what being all in takes. It need not be the trained stack: all in always stands
    for all in. Each comes with its share, and with whether to call where the trained row folds.
    That is for raises below the smallest trained one: the smaller they are, the less they can
    make us fold.
    """
    targets = [stack if branch.is_all_in
               else min(stack, round(level * branch.level / node.level)) for branch in node.raises]
    if raised_to >= targets[-1]:
        return [(node.raises[-1], 1.0, False)]
    if raised_to in targets:
        return [(node.raises[targets.index(raised_to)], 1.0, False)]
    above = next(i for i, target in enumerate(targets) if target > raised_to)
    # The pseudo-harmonic mapping, with every raise as a share of the pot after calling.
    size, high = ((amount - level) / (2 * level) for amount in (raised_to, targets[above]))
    low = (targets[above - 1] - level) / (2 * level) if above else 0.0
    share_of_low = (high - size) * (1 + low) / ((high - low) * (1 + size))
    return [(node.raises[max(above - 1, 0)], share_of_low, above == 0),
            (node.raises[above], 1 - share_of_low, False)]
