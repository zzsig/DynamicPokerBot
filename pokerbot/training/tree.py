"""The betting of a trained strategy as tables: what can happen, and what the strategy does."""

import math

import numpy as np

from pokerbot.game.suits import different_flops
from pokerbot.game.table import BIG_BLIND, SMALL_BLIND, STREETS
from pokerbot.strategies.strategy import CALL_MARGIN
from pokerbot.strategies.trained import TrainedStrategy
from pokerbot.training.c_exact import ACTS, FOLDED, ROW, SHOWDOWN, c_functions
from pokerbot.training.exact_flop import HANDS, hand_numbers


class Tree:
    """The trained betting situations as a table, with the actions of each one side by side."""

    def __init__(self, root):
        count_spots = c_functions().exact_spots
        nodes, rows = self._walk(root)
        self.nodes = nodes
        self.rows = np.array(rows, dtype=ROW)
        before = self.rows[(self.rows["kind"] == ACTS) & (self.rows["street"] == 0)]
        children = np.concatenate([np.arange(row["child"], row["child"] + row["count"])
                                   for row in before])
        begins = (self.rows["kind"] == ACTS) & (self.rows["street"] == 1)
        self.starts = children[begins[children]].astype(np.int64)
        # The situations with a choice, and how many actions they have in all.
        self.choices = {
            (player, street): [node for node in nodes if len(node.branches) > 1
                               and node.player == player and node.street == name]
            for player in range(2) for street, name in enumerate(STREETS)}
        self.widths = {key: sum(len(node.branches) for node in choices)
                       for key, choices in self.choices.items()}
        self.spots = count_spots(self.rows, len(self.rows), self.starts, len(self.starts),
                                 np.empty(len(self.rows), dtype=np.int64))

    def _walk(self, root) -> tuple[list, list[tuple]]:
        """All situations, with a row for each. What follows one comes later, side by side."""
        nodes, rows = [root], []
        # For each one: what both players have put in, and who folded.
        put_in, folder = [(BIG_BLIND // SMALL_BLIND, 1)], [None]
        for i, node in enumerate(nodes):  # `nodes` grows on the way
            street = STREETS.index(node.street)
            if not node.branches:
                lost = put_in[i][folder[i]] if folder[i] is not None else node.level
                kind = SHOWDOWN if folder[i] is None else FOLDED
                rows.append((kind, street, folder[i] or 0, 0, 0, 0, lost, -1, 0.0))
                continue
            rows.append((ACTS, street, node.player, len(nodes), len(node.branches), node.start, 0,
                         *self._rule(node, put_in[i])))
            for number, branch in enumerate(node.branches):
                folds = node.is_fold and number == node.is_call
                paid = list(put_in[i])
                if not folds:
                    paid[node.player] = node.level if number == 0 else branch.level
                nodes.append(branch)
                put_in.append(tuple(paid))
                folder.append(node.player if folds else None)
        return nodes, rows

    @staticmethod
    def _rule(node, put_in) -> tuple[int, float]:
        """`rule_action` for this situation: which raise strong hands make, or -1, and how strong
        the others must be to call. The trainer's counting in small blinds makes no difference."""
        pot, level = sum(put_in), max(put_in)
        to_call = level - put_in[node.player]
        best = -1
        if node.raises:
            sizes = [branch.level for branch in node.raises]
            best = min(range(len(sizes)), key=lambda i: abs(sizes[i] - (level + pot + to_call)))
            best += node.is_call + node.is_fold
        return best, CALL_MARGIN * (to_call / (pot + to_call)) if to_call else -math.inf


class Shares:
    """The chance of each action for each group of cards, or -1 where training never came."""

    def __init__(self, strategy: TrainedStrategy, tree: Tree):
        self._strategy, self._tree = strategy, tree
        self.preflop = [self._table(player, 0, strategy._groups[0]) for player in range(2)]
        self.late = [{street: self._table(player, street) for street in (2, 3)}
                     for player in range(2)]

    def flop(self, player: int, flop: int) -> np.ndarray:
        """The same for one flop, by hand number."""
        possible, numbers = hand_numbers(different_flops()[flop][0])
        groups = self._strategy._groups[1][flop * math.comb(49, 2) + numbers]
        shares = np.zeros((self._tree.widths[player, 1], HANDS), dtype=np.float32)
        shares[:, possible] = self._table(player, 1, groups)
        return shares

    def _table(self, player: int, street: int, groups=None) -> np.ndarray:
        choices, name = self._tree.choices[player, street], STREETS[street]
        hands = self._strategy._hands[name]
        groups = np.arange(hands) if groups is None else groups.astype(np.int64)
        table = np.empty((self._tree.widths[player, street], len(groups)), dtype=np.float32)
        if choices and not c_functions().exact_shares(
                self._strategy._sums[name, player], hands,
                np.array([node.start for node in choices]),
                np.array([len(node.branches) for node in choices]), len(choices),
                groups, len(groups), table):
            raise ValueError("A training total is too large for the trainer's file format")
        return table


class AlwaysCalls:
    """Stands in for `Shares`: a player who only checks and calls."""

    def __init__(self, shares: Shares, tree: Tree):
        self._tree = tree
        self.preflop = [self._first_only(player, 0, HANDS) for player in range(2)]
        self.late = [{street: self._first_only(player, street, table.shape[1])
                      for street, table in shares.late[player].items()} for player in range(2)]

    def flop(self, player: int, flop: int) -> np.ndarray:
        return self._first_only(player, 1, HANDS)

    def _first_only(self, player: int, street: int, columns: int) -> np.ndarray:
        table = np.zeros((self._tree.widths[player, street], columns), dtype=np.float32)
        table[[node.start for node in self._tree.choices[player, street]]] = 1
        return table
