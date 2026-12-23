"""The near-GTO strategy: from what the bot can see to a probability for each action.

The strategy stores one row per situation: position, betting so far, and either the starting
hand or one of 50 strength groups for the cards. Where it has no usable row there are gaps to
fill, and `gaps` picks how:

- "uniform" plays every listed action equally often, exactly as the release does.
- "nearest" borrows the row of the closest hand strength with the same betting. If there is
  none, `rule_action` decides from the hand's strength and the price of calling.

The strategy raises too freely over bets in situations it was trained on only a little. That covers
nearly every bet it faces on the turn and river. `thin_raises` picks what to do there:

- "keep" plays the stored raises.
- "strong" keeps raising very strong hands and calls with the others.
- "call" always calls instead, so the bot almost never raises over a bet on the turn or river, even
  with the best hand.

None of this depends on who the opponent is or how they have played.
"""

import json
from bisect import bisect_left
from dataclasses import dataclass, replace
from pathlib import Path
from random import Random
from typing import NamedTuple

import numpy as np

from pokerbot import baseline
from pokerbot.cards import COMBOS, preflop_class
from pokerbot.table import (
    BIG_BLIND, BOARD_SIZE, CALL, CHECK, FOLD, SMALL_BLIND, STACK, Action, PlayerActed, View,
)

GAPS = ("nearest", "uniform")
THIN_RAISES = ("keep", "strong", "call")
# How far, in equity against a random hand, "nearest" may look for a similar hand.
MAX_STRENGTH_GAP = 0.15
# Searching for a similar bet size is slow, so only this many similar hands are tried with it.
MAX_TRANSLATED_NEIGHBOURS = 6
# The rule's limits, in equity against a random hand. An opponent who bets big rarely has a
# random hand, so calling needs more than the break-even price. Against an all-in on the first
# bet the limit is 0.64: pairs of sixes and up, strong aces and the best suited kings, which is
# close to the choice that gives an all-in player the least.
CALL_MARGIN = 1.3
RAISE_STRENGTH = 0.8
# Rows with fewer training visits than this count as thinly trained.
THIN_VISITS = 3000
# What "strong" counts as a very strong hand, in equity against a random hand. Before the flop
# that is a pair of queens or better.
VERY_STRONG = {"preflop": 0.8, "flop": 0.9, "turn": 0.9, "river": 0.9}


@dataclass(frozen=True, slots=True)
class Decision:
    actions: tuple[Action, ...]
    probabilities: tuple[float, ...]
    # "exact": the stored row. "translated": the row for a similar bet size.
    # "called": any of these rows, thinly trained, with its raises turned into calls.
    # "neighbour": the row for a similar hand. "rule" and "uniform": no row was found.
    source: str

    def pick(self, rng: Random) -> Action:
        return rng.choices(self.actions, weights=self.probabilities)[0]

    def probability(self, action: Action) -> float:
        return sum(p for a, p in zip(self.actions, self.probabilities) if a == action)


def rule_action(view: View, menu: tuple[Action, ...], strength: float) -> Action:
    """What to do with no row to follow: bet strong hands, and call only at a good price."""
    raises = [action for action in menu if action.kind == "raise"]
    if raises and strength >= RAISE_STRENGTH:
        pot_sized = max(view.street_bets) + view.pot + view.to_call
        return min(raises, key=lambda action: abs(action.raise_to - pot_sized))
    if not view.to_call:
        return CHECK
    price = view.to_call / (view.pot + view.to_call)
    return CALL if strength >= CALL_MARGIN * price else FOLD


class Row(NamedTuple):
    names: tuple[str, ...]
    probabilities: list[float]
    state: int  # baseline.ZERO_MASS, UNIFORM or LEARNED
    visits: int  # how often training visited it


class Rows:
    """The stored rows, memory-mapped so that several processes can share them."""

    def __init__(self, folder: Path, meta: dict):
        def mapped(name, dtype):
            return np.memmap(folder / f"{name}.bin", dtype=dtype, mode="r")

        self.menus = [tuple(menu) for menu in meta["menus"]]
        self._keys = mapped("keys", "S16")
        self._raw = mapped("keys", "u1").reshape(-1, 16)
        self._menu = mapped("menus", "u1")
        self._offsets = mapped("offsets", "<u4")
        self._probabilities = mapped("probabilities", "<f4")
        self._states = mapped("states", "u1")
        self._visits = mapped("visits", "<u4")

    def __len__(self):
        return len(self._keys)

    def find(self, key: str) -> Row | None:
        digest = bytes.fromhex(key)
        i = int(np.searchsorted(self._keys, digest))
        if i == len(self._keys) or self._raw[i].tobytes() != digest:
            return None
        names = self.menus[self._menu[i]]
        start = int(self._offsets[i])
        row = self._probabilities[start:start + len(names)].tolist()
        return Row(names, row, int(self._states[i]), int(self._visits[i]))


class _Usable:
    """The rows that translation may choose from, in the form the project's code expects."""

    def __init__(self, rows: Rows, lowest_state: int):
        self._rows, self._lowest_state = rows, lowest_state

    def get(self, key):
        found = self._rows.find(key)
        return found if found is not None and found.state >= self._lowest_state else None


@dataclass(frozen=True, slots=True)
class _FixedGroup:
    """Stands in for the project's card tables when the strength group is already known."""

    group: int

    def bucket(self, hole, board):
        return self.group


@dataclass(frozen=True, slots=True)
class Spot:
    """A decision in the project's own terms, without the player's cards settled yet."""

    view: View
    observation: object
    menu: tuple
    actions: tuple[Action, ...]


class GtoStrategy:
    def __init__(self, data: Path | None = None, gaps: str = "nearest", thin_raises: str = "keep",
                 bucket=None):
        """`bucket(hole, board)` replaces the downloaded card tables, for tests."""
        if gaps not in GAPS:
            raise ValueError(f"gaps must be one of {GAPS}")
        if thin_raises not in THIN_RAISES:
            raise ValueError(f"thin_raises must be one of {THIN_RAISES}")
        data = Path(data) if data is not None else baseline.data_dir()
        folder = baseline.store_dir(data)
        if not (folder / "meta.json").exists():
            raise FileNotFoundError("Run `python -m pokerbot.baseline` first to get the strategy")
        meta = json.loads((folder / "meta.json").read_text())
        if meta["format"] != baseline.STORE_FORMAT:
            raise ValueError(f"Delete {folder} and run `python -m pokerbot.baseline` again")
        self.gaps = gaps
        self.thin_raises = thin_raises
        self.folder = folder
        self.rows = Rows(folder, meta)
        baseline.use_source(data)
        self._bucket = bucket or baseline.load_card_tables(data)
        self._usable = _Usable(self.rows, baseline.LEARNED if gaps == "nearest" else baseline.UNIFORM)
        self._neighbours = {street: _by_closeness(street, meta["strength"][street])
                            for street in BOARD_SIZE}
        self._strength = {street: {_group(street, name): value for name, value in table.items()}
                          for street, table in meta["strength"].items()}
        from src.blueprint import abstraction, action_translation
        from src.game import observation, types

        self._abstraction, self._translation = abstraction, action_translation
        self._observation, self._types = observation, types
        self._options = action_translation.TranslationOptions()

    def checksums(self) -> dict[str, str]:
        """SHA256 of every file this strategy was loaded from. Takes several seconds."""
        return {path.name: baseline.file_sha256(path) for path in sorted(self.folder.iterdir())}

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
        by_group = {}
        for i, hole in enumerate(COMBOS):
            if hole[0] in view.board or hole[1] in view.board:
                continue
            group = self.card_group(hole, view.board)
            if group not in by_group:
                by_group[group] = self.decide_for(spot, group).probabilities
            table[i] = by_group[group]
        return spot.actions, table

    def card_group(self, hole, board):
        """What the strategy knows about the cards: a starting hand or a strength group."""
        return self._bucket(hole, board) if board else preflop_class(hole)

    def spot(self, view: View) -> Spot:
        observation = self._observe(view)
        menu = self._abstraction.schema_choices(observation, baseline.SCHEMA)
        actions = tuple(Action(choice.action.kind.value, choice.action.raise_to or 0)
                        for choice in menu)
        return Spot(view, observation, menu, actions)

    def decide_for(self, spot: Spot, group) -> Decision:
        """The action probabilities if the player to act held cards from `group`."""
        found = self._row(spot, group)
        if found is not None and found.state == baseline.LEARNED:
            return self._follow(spot, group, found, "exact")
        if found is not None and self.gaps == "uniform":
            return self._uniform(spot)
        row, translatable = self._translate(spot, group)
        if row is not None:
            return self._follow(spot, group, row, "translated")
        if self.gaps == "uniform":
            return self._uniform(spot)
        return self._fill_gap(spot, group, translatable)

    def _follow(self, spot, group, row: Row, source: str) -> Decision:
        """Play a stored row, which may be borrowed, with a hand from `group`."""
        view = spot.view
        thin = view.to_call and row.visits < THIN_VISITS
        if thin and (self.thin_raises == "call" or self.thin_raises == "strong"
                     and self._strength[view.street][group] < VERY_STRONG[view.street]):
            return _calls_for_raises(spot, row.probabilities)
        return Decision(spot.actions, tuple(row.probabilities), source)

    def _uniform(self, spot):
        return Decision(spot.actions, (1 / len(spot.actions),) * len(spot.actions), "uniform")

    def _fill_gap(self, spot, group, translatable) -> Decision:
        street = spot.view.street
        for count, neighbour in enumerate(self._neighbours[street][group]):
            found = self._row(spot, neighbour)
            if found is not None and found.state == baseline.LEARNED:
                return self._follow(spot, group, found, "neighbour")
            if translatable and count < MAX_TRANSLATED_NEIGHBOURS:
                row, _ = self._translate(spot, neighbour)
                if row is not None:
                    return self._follow(spot, group, row, "neighbour")
        action = rule_action(spot.view, spot.actions, self._strength[street][group])
        return Decision(spot.actions, tuple(float(a == action) for a in spot.actions), "rule")

    def _cards(self, spot, group):
        """The observation and card table that make the project's code see `group`."""
        if spot.view.street == "preflop":
            suits = "cc" if group[2:] == "s" else "cd"
            hole = (group[0] + suits[0], group[1] + suits[1])
            return replace(spot.observation, hole_cards=hole), _FixedGroup(-1)
        return spot.observation, _FixedGroup(group)

    def _row(self, spot, group):
        observation, cards = self._cards(spot, group)
        key = self._abstraction.information_key(
            observation, spot.menu, schema=baseline.SCHEMA, equity_cards=cards)
        found = self.rows.find(key)
        if found is None:
            return None
        if found.names != tuple(choice.name for choice in spot.menu):
            raise ValueError("The stored actions do not match this situation")
        return found

    def _translate(self, spot, group):
        """(row for the most similar known bet sizes or None, whether any size was unknown)."""
        observation, cards = self._cards(spot, group)
        result = self._translation.translate(
            observation, spot.menu, self._usable, (), self._options,
            schema=baseline.SCHEMA, equity_cards=cards)
        row = None if result.key is None else self._usable.get(result.key)
        return row, bool(result.states)

    def _observe(self, view: View):
        """The same information in the project's format."""
        observation, types = self._observation, self._types
        events = [
            observation.HandStarted("hand", ("seat-0", "seat-1"), (STACK, STACK), view.button,
                                    SMALL_BLIND, BIG_BLIND, "0.01"),
            observation.BlindPosted(view.button, SMALL_BLIND),
            observation.BlindPosted(1 - view.button, BIG_BLIND),
        ]
        for event in view.history:
            street = types.Street(event.street)
            if isinstance(event, PlayerActed):
                action = types.Action(types.ActionKind(event.action.kind),
                                      event.action.raise_to or None)
                events.append(observation.ActionTaken(event.seat, street, action, event.paid))
            else:
                events.append(observation.BoardDealt(street, event.cards))
        kinds = ("fold", view.passive.kind) + (("raise",) if view.can_raise else ())
        legal = types.LegalActions(tuple(map(types.ActionKind, kinds)), view.to_call,
                                   view.min_raise_to, view.max_raise_to)
        events.append(observation.Decision(view.seat, legal))
        return observation.replay(tuple(events), view.seat, view.hole)


def _calls_for_raises(spot, row) -> Decision:
    raised = sum(p for a, p in zip(spot.actions, row) if a.kind == "raise")
    chances = tuple(p + raised if a == CALL else 0.0 if a.kind == "raise" else p
                    for a, p in zip(spot.actions, row))
    return Decision(spot.actions, chances, "called")


def _group(street, name):
    return name if street == "preflop" else int(name)


def _by_closeness(street, strength):
    """For each card group, the others of similar strength, closest first."""
    ranked = sorted((value, _group(street, name)) for name, value in strength.items())
    result = {}
    for value, group in ranked:
        low = bisect_left(ranked, value - MAX_STRENGTH_GAP, key=lambda item: item[0])
        high = bisect_left(ranked, value + MAX_STRENGTH_GAP, key=lambda item: item[0])
        near = [item for item in ranked[low:high] if item[1] != group]
        result[group] = [g for _, g in sorted(near, key=lambda item: abs(item[0] - value))]
    return result
