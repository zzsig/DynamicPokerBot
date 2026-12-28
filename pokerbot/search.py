"""Work out the later streets while playing, instead of looking them up.

Before the turn, or before the flop with `Settings.first_street`, the bot follows a stored
strategy. From then on, `SearchStrategy` solves the hand it is in, with the real board, pot and bets:

1. It works out how likely each player is to hold every hand, from what the stored strategy does
   with that hand in the betting so far.
2. It solves the rest of the hand from the start of the street (see `solver` and `flop`).
3. If a player then makes a bet that was not considered, it adds that bet and solves the street
   again. What the bot itself could have done before that bet stays as it was, because that is
   how it really played.
4. When the next street comes, the hands are weighed by the solution of the last one, and the new
   street is solved.

The answer depends only on the public cards and betting, never on the bot's own cards, and the
same situation always gives the same answer. It does not depend on who the opponent is. The other
player may not play like the stored strategy, so `Settings.surprise` keeps hands possible that
the strategy would not have played this way.
"""

import math
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from pokerbot.boards import HOLDS, combo_index
from pokerbot.cards import COMBOS, DECK
from pokerbot.flop import FlopSolution, build_flop
from pokerbot.flop import check_library as check_flop_library
from pokerbot.solver import (
    CALL_MOVE, FOLD_MOVE, BotSizes, Node, Sizes, Solution, build, check_library)
from pokerbot.strategy import Decision
from pokerbot.table import (
    BOARD_SIZE, FOLD, STREETS, Action, BoardDealt, Hand, PlayerActed, View)


@dataclass(frozen=True, slots=True)
class Settings:
    first_street: str = "turn"  # the first one to solve: "flop" or "turn"
    flop: Sizes = Sizes((0.33, 0.75), (1.0,), 2, all_in_until=4)
    # The later bets considered during the flop.
    turn_on_flop: Sizes = Sizes((0.75,), (), 1, all_in_until=4)
    river_on_flop: Sizes = Sizes((0.75,), (), 1, all_in_until=4)
    turn: Sizes = Sizes((0.5, 1.0), (1.0,), 2, all_in_until=4)
    # The river bets considered during the turn.
    river_on_turn: Sizes = Sizes((0.75,), (), 1, all_in_until=4)
    river: Sizes = Sizes((0.33, 0.75, 1.5), (1.0,), 3, all_in_until=4)
    flop_rounds: int = 500
    turn_rounds: int = 200
    turn_cards: int = 12  # river cards used in each round
    river_rounds: int = 300
    # How often the other player is taken to act at random instead of by the strategy.
    surprise: float = 0.1


@dataclass(frozen=True, slots=True)
class SolvedSpot:
    """A decision on a solved street."""

    view: View
    actions: tuple[Action, ...]


class _Cache:
    """Remembers the latest results."""

    def __init__(self, size: int):
        self._size, self._items = size, OrderedDict()

    def clear(self) -> None:
        self._items.clear()

    def get(self, key, make):
        if key not in self._items:
            self._items[key] = make()
            if len(self._items) > self._size:
                self._items.popitem(last=False)
        self._items.move_to_end(key)
        return self._items[key]


def views(button: int, stack: int, history):
    """(what the player to act saw, their action) for every action. The hole cards are made up."""
    board = tuple(card for event in history if isinstance(event, BoardDealt)
                  for card in event.cards)
    spare = [card for card in DECK if card not in board]
    hand = Hand([*spare[:4], *board, *spare[4:9 - len(board)]], button, stack)
    for event in history:
        if isinstance(event, PlayerActed):
            yield hand.view(), event.action
            hand.act(event.action)


def _move(action: Action) -> int:
    return action.raise_to if action.kind == "raise" else (
        FOLD_MOVE if action.kind == "fold" else CALL_MOVE)


def _split(history) -> tuple[tuple, tuple[tuple[int, int], ...]]:
    """The history up to the last cards dealt, and each (seat, move) after that."""
    start = max(i for i, event in enumerate(history) if isinstance(event, BoardDealt)) + 1
    return tuple(history[:start]), tuple(
        (event.seat, _move(event.action)) for event in history[start:])


class SearchStrategy:
    """Can be used wherever `base` can. `base` decides before the first solved street.

    Solving works for every stack that `base` can play.
    """

    def __init__(self, base, settings: Settings = Settings()):
        check_library()  # now, and not in the middle of a hand
        if settings.first_street == "flop":
            check_flop_library()
        self.base, self.settings = base, settings
        self.solved_streets = STREETS[STREETS.index(settings.first_street):]
        self._ranges, self._solutions = _Cache(64), _Cache(64)
        self._tables, self._roots = _Cache(64), _Cache(256)

    def checksums(self) -> dict[str, str]:
        return self.base.checksums()

    def decide(self, view: View) -> Decision:
        """The strategy's action probabilities for the player to act."""
        return self.decide_for(self.spot(view), self.card_group(view.hole, view.board))

    def card_group(self, hole, board):
        """On a solved street every hand is its own group."""
        if len(board) < BOARD_SIZE[self.solved_streets[0]]:
            return self.base.card_group(hole, board)
        return combo_index(hole)

    def spot(self, view: View):
        """The actions to choose from. Nothing is solved until `decide_for` needs it."""
        if view.street not in self.solved_streets:
            return self.base.spot(view)
        start, moves = _split(view.history)
        node, _ = self._follow(view.seat, view.button, view.stack, start, moves)
        return SolvedSpot(view, tuple(
            FOLD if move == FOLD_MOVE else view.passive if move == CALL_MOVE
            else Action("raise", move) for move in node.moves))

    def decide_for(self, spot, group) -> Decision:
        """The action probabilities if the player to act held cards from `group`."""
        if not isinstance(spot, SolvedSpot):
            return self.base.decide_for(spot, group)
        view = spot.view
        key = view.seat, view.button, view.stack, view.history
        table = self._tables.get(key, lambda: self._table(*key))
        return Decision(spot.actions, tuple(table[group].tolist()), "solved")

    def _table(self, seat: int, button: int, stack: int, history) -> np.ndarray:
        start, moves = _split(history)
        node, extra = self._follow(seat, button, stack, start, moves)
        return self._solve(seat, button, stack, start, extra).strategy(node.path)

    # The betting on a solved street. `extra` lists the (path, seat, move) of every bet that was
    # not considered, in the order they were made.

    def _root(self, seat: int, button: int, stack: int, start, extra) -> Node:
        def make():
            level = sum(event.paid for event in start
                        if isinstance(event, PlayerActed) and event.seat == button)
            level += Hand(DECK[:9], button, stack).contributed[button]
            sizes, added = self.settings, {}
            for path, _, move in extra:
                added[path] = (*added.get(path, ()), move)
            street = start[-1].street
            bot = self._bot_sizes(seat, stack, street, 2 * level)
            if street == "flop":
                return build_flop(level, 1 - button, sizes.flop, sizes.turn_on_flop,
                                  sizes.river_on_flop, added, stack, bot)
            on_turn = street == "turn"
            return build(level, 1 - button, sizes.turn if on_turn else sizes.river,
                         sizes.river_on_turn if on_turn else None, added, stack, bot)

        return self._roots.get((seat, button, stack, start, extra), make)

    def _follow(self, seat: int, button: int, stack: int, start, moves) -> tuple[Node, tuple]:
        """The situation after `moves`, and the bets that had to be added to get there."""
        extra, path = (), ()
        node = self._root(seat, button, stack, start, extra)
        for player, move in moves:
            if move not in node.moves:
                extra = (*extra, (path, player, move))
                node = self._root(seat, button, stack, start, extra)
                for step in path:
                    node = node.children[node.moves.index(step)]
            node = node.children[node.moves.index(move)]
            path = (*path, move)
        return node, extra

    def _solve(self, seat: int, button: int, stack: int, start, extra) -> Solution:
        """The solution that `seat` plays by from `start`, once the `extra` bets were made."""
        def make():
            settings, locks = self.settings, {}
            root = self._root(seat, button, stack, start, extra)
            if extra:
                before = self._solve(seat, button, stack, start, extra[:-1])
                node = self._root(seat, button, stack, start, extra[:-1])
                for move in extra[-1][0]:
                    if node.player == seat:
                        locks[node.path] = before.strategy(node.path)
                    node = node.children[node.moves.index(move)]
            board = tuple(card for event in start if isinstance(event, BoardDealt)
                          for card in event.cards)
            situation = board, root, self.ranges(seat, button, stack, start)

            def solve(rounds, keep=False, habits=None):
                if len(board) == 3:
                    return FlopSolution(*situation, rounds, locks=locks, keep_later=keep,
                                        habits=habits)
                return Solution(*situation, rounds, settings.turn_cards, locks, keep, habits, stack)

            rounds = {3: settings.flop_rounds, 4: settings.turn_rounds, 5: settings.river_rounds}
            return self._solution(button, stack, start, 1 - seat, solve, rounds[len(board)])

        return self._solutions.get((seat, button, stack, start, extra), make)

    def _bot_sizes(self, seat: int, stack: int, street: str, pot: int) -> BotSizes | None:
        """Bets that only the bot, in `seat`, considers on a street that starts with `pot` in the middle."""
        return None

    def _solution(self, button: int, stack: int, start, other: int, solve,
                  rounds: int) -> Solution:
        """Solve one situation against the player in seat `other`.

        `solve(rounds, keep=False, habits=None)` does it. `keep` is for a solution that is asked
        for `habits`.
        """
        return solve(rounds)

    # Which hands the players can have.

    def ranges(self, seat: int, button: int, stack: int, start) -> np.ndarray:
        """How likely each of `COMBOS` is for both players when a solved street begins.

        `seat` is the bot, and `start` the history up to and including the cards of that street.
        """
        return self._ranges.get((seat, button, stack, start), lambda: self._find_ranges(
            seat, button, stack, start))

    def _find_ranges(self, seat, button, stack, start) -> np.ndarray:
        if start[-1].street in self.solved_streets[1:]:
            earlier, moves = _split(start[:-1])
            result = self.ranges(seat, button, stack, earlier).copy()
            _, extra = self._follow(seat, button, stack, earlier, moves)
            solution = self._solve(seat, button, stack, earlier, extra)
            path = ()
            for player, move in moves:
                chances = solution.strategy(path)[:, solution.node(path).moves.index(move)]
                self._narrow(result, player, player != seat, chances,
                             len(solution.node(path).moves))
                path = (*path, move)
        else:
            result = np.ones((2, len(COMBOS)))
            for view, action in views(button, stack, start):
                chances, options = self._chances(view, action, start[-1].cards,
                                                 view.seat != seat)
                self._narrow(result, view.seat, view.seat != seat, chances, options)
        for event in start:
            if isinstance(event, BoardDealt):
                for card in event.cards:
                    result[:, HOLDS[card]] = 0
        return result

    def _narrow(self, ranges, player, is_other, chances, options) -> None:
        """Weigh the hands of `player` by the chance of the action they took."""
        surprise = self.settings.surprise if is_other else 0.0
        weights = ranges[player] * ((1 - surprise) * chances + surprise / options)
        # The bot can only be asked about an action it never takes if someone else chose it.
        if weights.sum() > 0:
            ranges[player] = weights / weights.sum()

    def _chances(self, view: View, action: Action, dead,
                 is_other: bool) -> tuple[np.ndarray, int]:
        """The chance of `action` with each hand, and how many options there were."""
        return self._base_chances(view, action, dead)

    def _base_chances(self, view: View, action: Action, dead) -> tuple[np.ndarray, int]:
        """The chance that the stored strategy takes `action` with each hand, and its options."""
        actions, table = self._base_table(view, dead)
        taken = _closest(actions, action)
        if taken is None:
            return np.ones(len(COMBOS)), len(actions)
        return table[actions.index(taken)], len(actions)

    def _base_table(self, view: View, dead) -> tuple[tuple[Action, ...], np.ndarray]:
        """The stored strategy's chance of each action (rows) with each hand (columns)."""
        spot = self.base.spot(view)
        table, by_group = np.zeros((len(spot.actions), len(COMBOS))), {}
        used = {*view.board, *dead}
        for i, hole in enumerate(COMBOS):
            if hole[0] in used or hole[1] in used:
                continue
            group = self.base.card_group(hole, view.board)
            if group not in by_group:
                by_group[group] = self.base.decide_for(spot, group).probabilities
            table[:, i] = by_group[group]
        return spot.actions, table


def _closest(actions, action: Action) -> Action | None:
    """The strategy's action that is most like the one taken, or None if there is none."""
    if action in actions:
        return action
    alike = [a for a in actions if a.kind == action.kind]
    if not alike:
        return None
    return min(alike, key=lambda a: abs(math.log(a.raise_to / action.raise_to)))
