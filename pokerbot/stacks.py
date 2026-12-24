"""Play any stack up to 100 big blinds with a strategy that was made for exactly 100.

`AnyStack` picks one of three ways, by how many chips are at stake in the hand:

- 100 big blinds: the strategy itself, unchanged.
- All in before the flop: up to `Settings.push_fold` the button goes all in or folds, and with any
  stack the big blind answers the button's all-in, both as solved in `pushfold`.
- Anything else: what the strategy would do with the same cards and betting at 100 big blinds, fitted
  to the real stack. A bet that would put in most of the stack becomes all in, and a raise that is
  no longer possible becomes a call.

The last one is a stopgap. The strategy does not know that the stacks are short, so it overrates
hands that need later bets to pay off. MEASUREMENTS.md says how much that costs.
"""

from dataclasses import dataclass, replace

from pokerbot import pushfold
from pokerbot.cards import preflop_class
from pokerbot.public import walk
from pokerbot.strategy import Decision
from pokerbot.table import BIG_BLIND, CALL, FOLD, STACK, Action, BoardDealt, View


@dataclass(frozen=True, slots=True)
class Settings:
    push_fold: int = 10 * BIG_BLIND  # the largest stack with which the button does so
    commit: float = 0.4  # a bet that puts in at least this share of the stack becomes all in


@dataclass(frozen=True, slots=True)
class PushFoldSpot:
    view: View
    actions: tuple[Action, ...]  # fold, and then the one that puts everything in


@dataclass(frozen=True, slots=True)
class FittedSpot:
    view: View
    actions: tuple[Action, ...]
    full: object  # the same spot at 100 big blinds
    places: tuple[int, ...]  # for each action there, its place in `actions`


class AnyStack:
    """Can be used wherever `base` can, with any stack up to the one that `base` was made for."""

    def __init__(self, base, settings: Settings = Settings()):
        self.base, self.settings = base, settings

    @property
    def gaps(self) -> str:
        return self.base.gaps

    def checksums(self) -> dict[str, str]:
        return self.base.checksums()

    def decide(self, view: View) -> Decision:
        """The strategy's action probabilities for the player to act."""
        return self.decide_for(self.spot(view), self.card_group(view.hole, view.board))

    def card_group(self, hole, board):
        """What `base` knows about the cards, and before the flop the starting hand as well."""
        group = self.base.card_group(hole, board)
        return group if board else (preflop_class(hole), group)

    def spot(self, view: View):
        if view.stack > STACK:
            raise ValueError(f"No strategy for stacks above {STACK} chips")
        if view.stack == STACK:
            return self.base.spot(view)
        if spot := self.push_fold_spot(view):
            return spot
        full = self.base.spot(at_full_stack(view))
        fitted = [self._fit(view, action) for action in full.actions]
        actions = tuple(dict.fromkeys(fitted))
        return FittedSpot(view, actions, full, tuple(map(actions.index, fitted)))

    def decide_for(self, spot, group) -> Decision:
        """The action probabilities if the player to act held cards from `group`."""
        if spot.view.street == "preflop":
            starting_hand, group = group
        if isinstance(spot, PushFoldSpot):
            push, call = pushfold.solve(spot.view.stack)
            on_button = spot.view.seat == spot.view.button
            stay = float((push if on_button else call)[pushfold.CLASS_INDEX[starting_hand]])
            return Decision(spot.actions, (1 - stay, stay), "push or fold")
        if isinstance(spot, FittedSpot):
            full = self.base.decide_for(spot.full, group)
            row = [0.0] * len(spot.actions)
            for place, probability in zip(spot.places, full.probabilities):
                row[place] += probability
            return Decision(spot.actions, tuple(row), full.source)
        return self.base.decide_for(spot, group)

    def push_fold_spot(self, view: View) -> PushFoldSpot | None:
        """The solved decision, where all in and folding are the only choices."""
        stay = self._all_in_or_fold(view)
        return PushFoldSpot(view, (FOLD, stay)) if stay else None

    def _all_in_or_fold(self, view: View) -> Action | None:
        """How to put everything in, where the only other choice is to fold."""
        if view.street != "preflop":
            return None
        if view.history:  # the big blind, facing an all-in as the button's first action
            return CALL if len(view.history) == 1 and not view.can_raise else None
        if view.stack > self.settings.push_fold:
            return None
        return Action("raise", view.max_raise_to) if view.can_raise else CALL

    def _fit(self, view: View, action: Action) -> Action:
        if action.kind != "raise":
            return action
        if not view.can_raise:
            return view.passive
        put_in = view.contributed[view.seat] + action.raise_to - view.street_bets[view.seat]
        if put_in >= self.settings.commit * view.stack:
            return Action("raise", view.max_raise_to)
        return view.raise_to(action.raise_to)


def at_full_stack(view: View) -> View:
    """The same cards and betting, as if both players had started the hand with `STACK`.

    With full stacks a raise has a smallest size. An all-in can be below it with short ones, and
    then it counts as that smallest raise. Only a call or fold can follow, so it is the last action.
    """
    size, history = BIG_BLIND, list(view.history)
    bets, contributed = list(view.street_bets), list(view.contributed)
    for i, (state, event) in enumerate(walk(view.history, view.button, view.stack)):
        if isinstance(event, BoardDealt):
            size = BIG_BLIND
        elif event.action.kind == "raise":
            smallest = min(max(state.bets) + size, state.bets[event.seat] + STACK
                           - state.paid[event.seat])
            missing = smallest - event.action.raise_to
            if missing > 0:
                bets[event.seat] += missing
                contributed[event.seat] += missing
                history[i] = replace(event, paid=event.paid + missing,
                                     action=Action("raise", bets[event.seat]))
            size = max(size, event.action.raise_to - max(state.bets))
    seat, stacks = view.seat, tuple(STACK - paid for paid in contributed)
    low = high = None
    if stacks[1 - seat]:
        high = bets[seat] + stacks[seat]
        low = min(high, max(bets) + size)
    return replace(view, stacks=stacks, street_bets=tuple(bets), contributed=tuple(contributed),
                   to_call=max(bets) - bets[seat], min_raise_to=low, max_raise_to=high,
                   history=tuple(history))
