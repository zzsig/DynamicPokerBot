"""A heads-up no-limit hold'em hand: fixed blinds, equal stacks, no ante and no rake.

With unequal stacks, only as many chips as the shorter one count in a hand. The rest could never be
lost or won, so a hand is always played with two stacks of that size.

The button posts the small blind and acts first before the flop. The other player acts first
on later streets. Amounts are whole chips, and a raise is given as the total bet on the
street ("raise to"), not as the amount added.
"""

from dataclasses import dataclass
from random import Random

from pokerbot.game.cards import DECK, compare

SMALL_BLIND = 50
BIG_BLIND = 100
STACK = 10_000
STREETS = ("preflop", "flop", "turn", "river")
BOARD_SIZE = {"preflop": 0, "flop": 3, "turn": 4, "river": 5}


@dataclass(frozen=True, slots=True)
class Action:
    kind: str  # "fold", "check", "call" or "raise"
    raise_to: int = 0

    def __str__(self):
        return f"raise to {self.raise_to}" if self.kind == "raise" else self.kind


FOLD, CHECK, CALL = Action("fold"), Action("check"), Action("call")


@dataclass(frozen=True, slots=True)
class PlayerActed:
    seat: int
    street: str
    action: Action
    paid: int


@dataclass(frozen=True, slots=True)
class BoardDealt:
    street: str
    cards: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class View:
    """What the player to act can see: their own cards and everything public."""

    seat: int
    button: int
    hole: tuple[str, ...]
    board: tuple[str, ...]
    street: str
    stacks: tuple[int, int]
    street_bets: tuple[int, int]
    contributed: tuple[int, int]
    to_call: int
    min_raise_to: int | None  # None when raising is not allowed
    max_raise_to: int | None
    history: tuple[PlayerActed | BoardDealt, ...]

    @property
    def pot(self) -> int:
        return sum(self.contributed)

    @property
    def can_raise(self) -> bool:
        return self.min_raise_to is not None

    @property
    def stack(self) -> int:
        """What each player had at the start of the hand."""
        return self.stacks[self.seat] + self.contributed[self.seat]

    @property
    def passive(self) -> Action:
        """Check if it is free, otherwise call."""
        return CALL if self.to_call else CHECK

    def raise_to(self, amount: int) -> Action:
        """A raise moved into the legal range."""
        return Action("raise", max(self.min_raise_to, min(self.max_raise_to, amount)))


class Hand:
    """One hand in progress. Bots only ever receive `view()`, never this object."""

    def __init__(self, deck, button: int, stack: int = STACK):
        """`deck` starts with seat 0's two cards, seat 1's two cards, then the board."""
        if len(deck) < 9 or len(set(deck)) != len(deck) or not set(deck) <= set(DECK):
            raise ValueError("A hand needs at least nine different cards")
        if button not in (0, 1):
            raise ValueError("The button must be seat 0 or seat 1")
        if type(stack) is not int or stack < 1:
            raise ValueError("A stack must be a whole number of chips above zero")
        self.holes = (tuple(deck[0:2]), tuple(deck[2:4]))
        self.runout = tuple(deck[4:9])
        self.button = button
        self.street = "preflop"
        self.board: tuple[str, ...] = ()
        self.stack = stack
        self.stacks = [stack, stack]
        self.street_bets = [0, 0]
        self.contributed = [0, 0]
        self.history: list[PlayerActed | BoardDealt] = []
        self.folded: int | None = None
        self.finished = False
        self.actor = button
        self._acted = [False, False]
        self._raise_size = BIG_BLIND
        self._pay(button, min(SMALL_BLIND, stack))
        self._pay(1 - button, min(BIG_BLIND, stack))
        if not self.stacks[button]:  # the blinds took everything, so the cards decide
            self._end_street()

    @classmethod
    def deal(cls, rng: Random, button: int, stack: int = STACK) -> "Hand":
        return cls(rng.sample(DECK, 9), button, stack)

    def view(self) -> View:
        if self.finished:
            raise ValueError("The hand is over")
        seat = self.actor
        low, high = self._raise_bounds()
        return View(
            seat, self.button, self.holes[seat], self.board, self.street, tuple(self.stacks),
            tuple(self.street_bets), tuple(self.contributed), self._to_call(), low, high,
            tuple(self.history),
        )

    def act(self, action: Action) -> None:
        if self.finished:
            raise ValueError("The hand is over")
        seat, paid = self.actor, self._price(action)
        self.history.append(PlayerActed(seat, self.street, action, paid))
        if action.kind == "fold":
            self.folded, self.finished = seat, True
            return
        if action.kind == "raise":
            # An all-in below the minimum does not shrink the next minimum raise.
            self._raise_size = max(self._raise_size, action.raise_to - max(self.street_bets))
        self._pay(seat, paid)
        self._acted[seat] = True
        other = 1 - seat
        # A big blind who is all in has no decision left when the button calls.
        if action.kind == "raise" or (not self._acted[other] and self.stacks[other]):
            self.actor = other
        else:
            self._end_street()

    def _price(self, action: Action) -> int:
        """The chips that the player to act has to put in for this, if it is allowed."""
        to_call = self._to_call()
        if action.kind == "fold":
            return 0
        if action.kind == "check":
            if to_call:
                raise ValueError("Cannot check when facing a bet")
            return 0
        if action.kind == "call":
            if not to_call:
                raise ValueError("There is nothing to call")
            return to_call
        if action.kind != "raise":
            raise ValueError(f"Unknown action {action.kind!r}")
        low, high = self._raise_bounds()
        if type(action.raise_to) is not int or low is None or not low <= action.raise_to <= high:
            raise ValueError(f"Illegal raise to {action.raise_to}; allowed: {low} to {high}")
        return action.raise_to - self.street_bets[self.actor]

    def winnings(self) -> tuple[int, int]:
        """Each seat's net chips at the end of the hand."""
        if not self.finished:
            raise ValueError("The hand is not over")
        if self.folded is not None:
            result = 1 if self.folded == 1 else -1
        else:
            result = compare(self.holes[0], self.holes[1], self.board)
        # Chips the other player never matched go back to whoever bet them.
        amount = result * min(self.contributed)
        return amount, -amount

    def _to_call(self) -> int:
        owed = max(self.street_bets) - self.street_bets[self.actor]
        return min(owed, self.stacks[self.actor])

    def _raise_bounds(self) -> tuple[int, int] | tuple[None, None]:
        seat = self.actor
        if not self.stacks[1 - seat] or self.stacks[seat] <= self._to_call():
            return None, None
        high = self.street_bets[seat] + self.stacks[seat]
        return min(high, max(self.street_bets) + self._raise_size), high

    def _pay(self, seat: int, amount: int) -> None:
        self.stacks[seat] -= amount
        self.street_bets[seat] += amount
        self.contributed[seat] += amount

    def _end_street(self) -> None:
        while self.street != "river":
            self.street = STREETS[STREETS.index(self.street) + 1]
            cards = self.runout[len(self.board):BOARD_SIZE[self.street]]
            self.board += cards
            self.history.append(BoardDealt(self.street, cards))
            if all(self.stacks):
                self.street_bets = [0, 0]
                self._acted = [False, False]
                self._raise_size = BIG_BLIND
                self.actor = 1 - self.button
                return
        self.finished = True
