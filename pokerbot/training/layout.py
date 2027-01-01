"""The betting tree with similar situations side by side, as the trainer's C part needs it."""

from typing import NamedTuple

import numpy as np

from pokerbot.training.c_exact import ACTS, FOLDED, SHOWDOWN
from pokerbot.training.c_trainer import (
    ACT, ALL_IN, BATCH, EARLY, ENDED, FOLDS, GOES_ON, LANES, LINK, MOST_ACTIONS, NEXT_STREET, SHOWS,
    SPOT,
)
from pokerbot.training.tree import Tree


def nodes_of(tree: Tree) -> np.ndarray:
    """The betting situations, where those that leave no choice have become what follows them."""
    nodes = tree.rows.copy()
    for i in reversed(range(len(nodes))):  # children come after their parents
        if nodes[i]["kind"] == ACTS and nodes[i]["count"] == 1:
            nodes[i] = nodes[nodes[i]["child"]]
    if nodes["count"].max() > MOST_ACTIONS:
        raise ValueError(f"The betting tree has a situation with {nodes['count'].max()} actions. "
                         f"Training can only handle {MOST_ACTIONS}")
    return nodes


class Way(NamedTuple):
    """A way to a street's first situation, or to the end of the hand."""

    node: int
    act: int = -1  # where it comes from
    spot: int = -1
    lane: int = -1


class Layout:
    """Cuts the betting tree into groups of up to LANES situations of similar shape."""

    def __init__(self, nodes: np.ndarray):
        self.nodes = nodes
        self.streets = []  # from the flop on, a table of each kind for the C part
        self.lanes = []    # for each act there: the node and action in each lane
        ways_out = [self._before_the_flop()]  # of each batch of the street before
        for number in (1, 2, 3):
            street = _Street(nodes, number)
            for parent, ways in enumerate(ways_out):
                first, count = street.add(ways)
                if number > 1:
                    batch = self.streets[-1]["batches"][parent]
                    batch["kids"], batch["kid_count"] = first, count
            if number == 1:
                for row, node in zip(self.early, self.early_nodes):
                    row["place"] = street.places.get(node, -1)
            else:
                self.streets[-1]["act_links"] = street.connect(self.streets[-1]["acts"])
            self.streets.append(street.tables())
            self.lanes.append(street.lanes)
            ways_out = street.ways_out

    def _before_the_flop(self) -> list[Way]:
        order, ends = [0], []  # what follows a situation comes after it, side by side
        rows, width = [], 0
        for node in order:
            row = self.nodes[node]
            if row["kind"] == ACTS and row["street"] == 0:
                rows.append((row["player"], row["count"], width, len(order), -1))
                width += row["count"]
                order += range(row["child"], row["child"] + row["count"])
            else:
                rows.append((0, 0, 0, 0, 0))
                ends.append(node)
        self.early = np.array(rows, dtype=EARLY)
        self.early_nodes = order
        return [Way(node) for node in ends]


class _Street:
    """One street in the making. Spots, acts, links and batches are numbered as they come."""

    def __init__(self, nodes: np.ndarray, street: int):
        self.nodes, self.street = nodes, street
        self.spots, self.acts, self.links, self.batches = [], [], [], []
        self.lanes = []     # for each act: the node and action in each lane
        self.ways_out = []  # of each batch, to the next street
        self.places = {}    # for each node that begins the street: LANES * batch + lane
        self._links_of = {}  # for each act of the street before

    def add(self, ways: list[Way]) -> tuple[int, int]:
        """Add what follows one batch of the street before. Returns the number of the first new
        batch, and how many there are."""
        first = len(self.batches)
        for start, some in self._batches(ways):
            self._add_batch(start, some)
        return first, len(self.batches) - first

    def _batches(self, ways: list[Way]) -> list[tuple[int, list[Way]]]:
        """Put the ways into batches, each with what it starts with: a situation (0), or a hand that
        ended in one way. A situation fits the one in the lane before."""
        batches = []
        for start, kind in ((0, ACTS), (ALL_IN, SHOWDOWN), (ENDED, FOLDED)):
            found = []
            for way in sorted((way for way in ways if self.nodes[way.node]["kind"] == kind),
                              key=lambda way: -self._size(way.node)):
                for batch in found:
                    if len(batch) < LANES and self._fits(way.node, batch[-1].node):
                        batch.append(way)
                        break
                else:
                    found.append([way])
            batches += [(start, batch) for batch in found]
        return batches

    def _add_batch(self, start: int, ways: list[Way]) -> None:
        number, batch, out = len(self.batches), np.zeros((), dtype=BATCH), []
        batch["root"], batch["links"] = start, len(self.links)
        if start == 0:
            batch["root"] = self._add_spot([way.node for way in ways], number, out)
        for lane, way in enumerate(ways):
            self.places[way.node] = LANES * number + lane
            if start:
                row = self.nodes[way.node]
                batch["amounts"][:, lane] = row["amount"]
                if start == ENDED:
                    batch["amounts"][row["player"], lane] *= -1
        for act in sorted({way.act for way in ways} - {-1}):
            self._links_of.setdefault(act, []).append(len(self.links))
            self.links.append(_link(act, ways, number))
        batch["link_count"] = len(self.links) - batch["links"]
        self.batches.append(batch)
        self.ways_out.append(out)

    def _add_spot(self, nodes: list[int | None], batch: int, out: list[Way]) -> int:
        """Put situations side by side, and what follows them in this street. `nodes` has one for
        each lane, or None. The ways to the next street are added to `out`."""
        there = [self.nodes[node] for node in nodes if node is not None]
        number, first = len(self.spots), len(self.acts)
        count = max(row["count"] for row in there)
        self.spots.append((there[0]["player"], count, first, batch))
        self.acts += [np.zeros((), dtype=ACT) for _ in range(count)]
        self.lanes += [[] for _ in range(count)]
        for action in range(count):
            act = self.acts[first + action]
            follow = self._fill_act(first + action, nodes, action, number, out)
            if act["kinds"] == GOES_ON:
                act["child"] = self._add_spot(follow, batch, out)
        return number

    def _fill_act(self, number: int, nodes: list[int | None], action: int, spot: int,
                  out: list[Way]) -> list[int | None]:
        """One action of the situations side by side. Returns the situations that follow it."""
        act, follow = self.acts[number], [None] * LANES
        for lane, node in enumerate(nodes):
            if node is None or self.nodes[node]["count"] <= action:
                continue
            child = int(self.nodes[node]["child"]) + action
            kind = self._kind(child)
            act["kinds"] |= kind
            act["even"][lane] = 1 / self.nodes[node]["count"]
            act["width"] = lane + 1
            self.lanes[number].append((node, action))
            if kind in (FOLDS, SHOWS):
                act["amount"][lane] = self.nodes[child]["amount"]
            elif kind == NEXT_STREET:
                out.append(Way(child, number, spot, lane))
            else:
                follow[lane] = child
        return follow

    def _size(self, node: int) -> int:
        """The number of actions in this street from here on."""
        row = self.nodes[node]
        if row["kind"] != ACTS or row["street"] != self.street:
            return 0
        after = range(row["child"], row["child"] + row["count"])
        return int(row["count"]) + sum(self._size(child) for child in after)

    def _kind(self, node: int) -> int:
        row = self.nodes[node]
        if row["kind"] == FOLDED:
            return FOLDS
        if row["kind"] == SHOWDOWN:
            # What an all-in on the flop is worth depends on luck, like the next street.
            return NEXT_STREET if self.street == 1 else SHOWS
        return GOES_ON if row["street"] == self.street else NEXT_STREET

    def _fits(self, small: int, large: int) -> bool:
        """Whether everything that can follow the first situation can also follow the second."""
        ours, theirs = self.nodes[small], self.nodes[large]
        if ours["kind"] != ACTS:
            return True
        for action in range(ours["count"]):
            pair = ours["child"] + action, theirs["child"] + action
            if action == theirs["count"]:
                return False
            mine, other = (self._kind(node) for node in pair)
            if mine != other and {mine, other} != {SHOWS, NEXT_STREET}:
                return False
            if mine == GOES_ON and not self._fits(*pair):
                return False
        return True

    def connect(self, acts: np.ndarray) -> np.ndarray:
        """Tell the acts of the street before where their links are in the list that this
        returns."""
        flat = []
        for act, numbers in self._links_of.items():
            acts[act]["child"], acts[act]["links"] = len(flat), len(numbers)
            flat += numbers
        return np.array(flat, dtype=np.int32)

    def tables(self) -> dict[str, np.ndarray]:
        acts = np.array(self.acts, dtype=ACT)
        # Wide acts come first in the tables, so that their rows begin where the memory's do.
        order = np.argsort(-acts["width"], kind="stable")
        acts["first"][order] = np.cumsum([0, *acts["width"][order][:-1]])
        return {"spots": np.array(self.spots, dtype=SPOT), "acts": acts,
                "batches": np.array(self.batches, dtype=BATCH),
                "links": np.array(self.links, dtype=LINK),
                "act_links": np.zeros(0, dtype=np.int32)}


def _link(act: int, ways: list[Way], batch: int) -> np.ndarray:
    """How the lanes of an act of the street before continue in a batch."""
    link = np.zeros((), dtype=LINK)
    link["act"], link["batch"] = act, batch
    for lane, way in enumerate(ways):
        if way.act == act:
            link["spot"] = way.spot
            link["from"][lane], link["mask"][lane] = way.lane, -1
            link["to"][way.lane], link["to_mask"][way.lane] = lane, -1
    return link
