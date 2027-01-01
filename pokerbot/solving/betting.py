"""The betting on a street as a tree, for the bet sizes that a solution considers.

Betting is described by moves: `FOLD_MOVE`, `CALL_MOVE` for a check or call, and otherwise the
total bet on the street that a raise makes ("raise to").
"""

import math
from dataclasses import dataclass, field

from pokerbot.game.table import BIG_BLIND, STACK

FOLD_MOVE, CALL_MOVE = -1, 0
ACTS, FOLDED, SHOWDOWN, RIVER_COMES = range(4)  # the kinds of situations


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

    `first` is the seat that acts first. `river` gives the sizes for the river if this is the turn.
    `extra` adds raises, by path. `stack` is what both players started the hand with. `bot` gives
    one player other sizes.
    """
    return _Street(level, first, sizes, river, extra or {}, stack, bot).situation(
        (), (0, 0), first, BIG_BLIND, 0, False)


@dataclass(frozen=True, slots=True)
class _Street:
    """Builds the situations of one street. The fields are the arguments of `build`."""

    level: int
    first: int
    sizes: Sizes
    river: Sizes | None
    extra: dict[tuple[int, ...], tuple[int, ...]]
    stack: int
    bot: BotSizes | None

    def situation(self, path, bets, player, step, raises, checked) -> Node:
        """The situation after the moves in `path`, where `player` acts, with all that can follow.

        `bets` is what each player has bet on this street, `step` the least to raise by, and
        `raises` how many bets and raises there were. `checked` says whether another check or call
        ends the street.
        """
        put_in = (self.level + bets[0], self.level + bets[1])
        node = Node(ACTS, player, put_in, path)
        mine, theirs = bets[player], bets[1 - player]
        passive = (CALL_MOVE,) if mine == theirs else (FOLD_MOVE, CALL_MOVE)
        node.moves = (*passive, *self._raises(path, bets, player, step, raises))
        for move in node.moves:
            after = (*path, move)
            if move == FOLD_MOVE:
                child = Node(FOLDED, player, put_in, after)
            elif move == CALL_MOVE and (checked or mine != theirs):
                child = self._ending(after, self.level + theirs)
            elif move == CALL_MOVE:
                child = self.situation(after, bets, 1 - player, step, raises, True)
            else:
                raised = (move, theirs) if player == 0 else (theirs, move)
                child = self.situation(after, raised, 1 - player, max(step, move - theirs),
                                       raises + 1, True)
            node.children.append(child)
        return node

    def _raises(self, path, bets, player, step, raises) -> list[int]:
        """The bets or raises that `player` may make, each as the total bet on the street that it
        leads to."""
        mine, theirs = bets[player], bets[1 - player]
        limit = self.stack - self.level
        if theirs >= limit:
            return []
        sizes = self.bot.sizes if self.bot and player == self.bot.seat else self.sizes
        lowest = min(limit, theirs + step)
        pot_after_call = 2 * (self.level + theirs)
        amounts = {limit} if limit - theirs <= sizes.all_in_until * pot_after_call else set()
        if raises < sizes.most_raises:
            for share in sizes.raises if raises else sizes.bets:
                amount = max(lowest, theirs + round(share * pot_after_call))
                close = amount - mine >= sizes.all_in_from * (limit - mine)
                amounts.add(limit if close else amount)
        amounts.update(self.extra.get(path, ()))
        return sorted(amounts)

    def _ending(self, path, level: int) -> Node:
        """What follows once both players have put in `level` chips: the river, or the showdown."""
        if self.river is None or level >= self.stack:
            return Node(SHOWDOWN, -1, (level, level), path)
        node = Node(RIVER_COMES, -1, (level, level), path)
        node.river = build(level, self.first, self.river, stack=self.stack,
                           bot=self.bot and self.bot.next)
        return node


def build_flop(level: int, first: int, flop: Sizes, turn: Sizes, river: Sizes, extra=None,
               stack: int = STACK, bot: BotSizes | None = None) -> Node:
    """The betting from the flop on. The arguments are those of `build`."""
    root = build(level, first, flop, turn, extra, stack, bot)
    for node in in_order(root):
        if node.kind == RIVER_COMES:  # here: the turn
            node.river = build(node.put_in[0], first, turn, river, stack=stack,
                               bot=bot and bot.next)
    return root


def in_order(root: Node) -> list[Node]:
    """All nodes of one street, parents first, with the children of each node side by side."""
    order = [root]
    for node in order:
        order.extend(node.children)
    return order


def number(root: Node, first_slot: int) -> tuple[list[Node], int]:
    """Number the nodes of one street, and give each its rows. Returns the next free row too."""
    nodes = in_order(root)
    for place, node in enumerate(nodes):
        node.number, node.slot = place, first_slot
        first_slot += len(node.children)
    return nodes, first_slot


def rows_of(nodes: list[Node], after: dict[int, int]) -> list[tuple[int, ...]]:
    """What the C part needs to know about the nodes of one street. `after` has the number of the
    betting that follows each node where a card comes."""
    return [(node.kind, node.player,
             node.children[0].number if node.children else after.get(id(node), 0),
             len(node.children), node.slot, min(node.put_in)) for node in nodes]
